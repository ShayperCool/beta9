/*
 * vgpu_gl.c - OpenGL, OpenGL ES, EGL, and GLX VRAM + optional render/compute isolation.
 *
 * Intercepts GLVND / NVIDIA OpenGL, GLES, EGL, and GLX calls via LD_PRELOAD,
 * dlsym, eglGetProcAddress, and glXGetProcAddress(ARB):
 *   - Enforces container-wide VRAM quota on buffers, textures (including compressed
 *     and DSA targets), and renderbuffers across multiple GL contexts / share groups
 *     (reporting spec-compliant GL_OUT_OF_MEMORY via glGetError).
 *   - Virtualizes GL_NVX_gpu_memory_info queries (dedicated / total / current free KB).
 *   - Applies optional duty-cycle pacing at SwapBuffers / Flush / Finish /
 *     DispatchCompute boundaries when BETA9_VGPU_SM_LIMIT_PERCENT < 100.
 */

#include "vgpu_internal.h"

#include <dlfcn.h>
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Minimal ABI-stable OpenGL / GLES / EGL / GLX types and constants */
typedef unsigned int GLenum;
typedef unsigned char GLboolean;
typedef unsigned int GLbitfield;
typedef int GLint;
typedef unsigned int GLuint;
typedef int GLsizei;
typedef ptrdiff_t GLsizeiptr;
typedef int64_t GLint64;
typedef void *EGLDisplay;
typedef void *EGLConfig;
typedef void *EGLSurface;
typedef void *EGLContext;
typedef unsigned int EGLBoolean;
typedef void *GLXDrawable;
typedef void *GLXContext;
typedef void *GLXFBConfig;

#define GL_NO_ERROR                                    0x0000U
#define GL_OUT_OF_MEMORY                               0x0505U

/* NVX GPU memory info queries (values in KB) */
#define GL_GPU_MEMORY_INFO_DEDICATED_VIDMEM_NVX        0x9047U
#define GL_GPU_MEMORY_INFO_TOTAL_AVAILABLE_MEMORY_NVX  0x9048U
#define GL_GPU_MEMORY_INFO_CURRENT_AVAILABLE_VIDMEM_NVX 0x9049U
#define GL_GPU_MEMORY_INFO_EVICTED_MEMORY_NVX          0x904BU

/* Buffer targets & bindings */
#define GL_ARRAY_BUFFER                                0x8892U
#define GL_ELEMENT_ARRAY_BUFFER                        0x8893U
#define GL_ARRAY_BUFFER_BINDING                        0x8894U
#define GL_ELEMENT_ARRAY_BUFFER_BINDING                0x8895U
#define GL_PIXEL_PACK_BUFFER                           0x88EBU
#define GL_PIXEL_UNPACK_BUFFER                         0x88ECU
#define GL_PIXEL_PACK_BUFFER_BINDING                   0x88EDU
#define GL_PIXEL_UNPACK_BUFFER_BINDING                 0x88EFU
#define GL_UNIFORM_BUFFER                              0x8A11U
#define GL_UNIFORM_BUFFER_BINDING                      0x8A28U
#define GL_TEXTURE_BUFFER                              0x8C2AU
#define GL_TEXTURE_BUFFER_BINDING                      0x8C2AU
#define GL_TRANSFORM_FEEDBACK_BUFFER                   0x8C8EU
#define GL_TRANSFORM_FEEDBACK_BUFFER_BINDING           0x8C8FU
#define GL_COPY_READ_BUFFER                            0x8F36U
#define GL_COPY_WRITE_BUFFER                           0x8F37U
#define GL_DRAW_INDIRECT_BUFFER                        0x8F3FU
#define GL_DRAW_INDIRECT_BUFFER_BINDING                0x8F43U
#define GL_SHADER_STORAGE_BUFFER                       0x90D2U
#define GL_SHADER_STORAGE_BUFFER_BINDING               0x90D3U
#define GL_DISPATCH_INDIRECT_BUFFER                    0x90EEU
#define GL_DISPATCH_INDIRECT_BUFFER_BINDING            0x90EFU
#define GL_ATOMIC_COUNTER_BUFFER                       0x92C0U
#define GL_ATOMIC_COUNTER_BUFFER_BINDING               0x92C1U

/* Texture targets & bindings */
#define GL_TEXTURE_2D                                  0x0DE1U
#define GL_TEXTURE_3D                                  0x806FU
#define GL_TEXTURE_BINDING_2D                          0x8069U
#define GL_TEXTURE_BINDING_3D                          0x806AU
#define GL_TEXTURE_RECTANGLE                           0x84F5U
#define GL_TEXTURE_BINDING_RECTANGLE                   0x84F6U
#define GL_TEXTURE_CUBE_MAP                            0x8513U
#define GL_TEXTURE_BINDING_CUBE_MAP                    0x8514U
#define GL_TEXTURE_CUBE_MAP_POSITIVE_X                 0x8515U
#define GL_TEXTURE_CUBE_MAP_NEGATIVE_Z                 0x851AU
#define GL_TEXTURE_2D_ARRAY                            0x8C1AU
#define GL_TEXTURE_BINDING_2D_ARRAY                    0x8C1DU
#define GL_TEXTURE_CUBE_MAP_ARRAY                      0x9009U
#define GL_TEXTURE_BINDING_CUBE_MAP_ARRAY              0x900AU
#define GL_TEXTURE_2D_MULTISAMPLE                      0x9100U
#define GL_TEXTURE_2D_MULTISAMPLE_ARRAY                0x9102U
#define GL_TEXTURE_BINDING_2D_MULTISAMPLE              0x9104U
#define GL_TEXTURE_BINDING_2D_MULTISAMPLE_ARRAY        0x9105U
#define GL_TEXTURE_TARGET                              0x1006U

/* Renderbuffer target & binding */
#define GL_RENDERBUFFER                                0x8D41U
#define GL_RENDERBUFFER_BINDING                        0x8CA7U

/* Pixel formats / types for unsized texture fallback */
#define GL_BYTE                                        0x1400U
#define GL_UNSIGNED_BYTE                               0x1401U
#define GL_SHORT                                       0x1402U
#define GL_UNSIGNED_SHORT                              0x1403U
#define GL_INT                                         0x1404U
#define GL_UNSIGNED_INT                                0x1405U
#define GL_FLOAT                                       0x1406U
#define GL_HALF_FLOAT                                  0x140BU
#define GL_RED                                         0x1903U
#define GL_ALPHA                                       0x1906U
#define GL_RGB                                         0x1907U
#define GL_RGBA                                        0x1908U
#define GL_LUMINANCE                                   0x1909U
#define GL_LUMINANCE_ALPHA                             0x190AU
#define GL_DEPTH_COMPONENT                             0x1902U
#define GL_BGR                                         0x80E0U
#define GL_BGRA                                        0x80E1U
#define GL_RG                                          0x8227U
#define GL_DEPTH_STENCIL                               0x84F9U

/* Common sized internal formats */
#define GL_R8                                          0x8229U
#define GL_R16                                         0x822AU
#define GL_RG8                                         0x822BU
#define GL_RG16                                        0x822CU
#define GL_R16F                                        0x822DU
#define GL_R32F                                        0x822EU
#define GL_RG16F                                       0x822FU
#define GL_RG32F                                       0x8230U
#define GL_R8I                                         0x8231U
#define GL_R8UI                                        0x8232U
#define GL_R16I                                        0x8233U
#define GL_R16UI                                       0x8234U
#define GL_R32I                                        0x8235U
#define GL_R32UI                                       0x8236U
#define GL_RG8I                                        0x8237U
#define GL_RG8UI                                       0x8238U
#define GL_RG16I                                       0x8239U
#define GL_RG16UI                                      0x823AU
#define GL_RG32I                                       0x823BU
#define GL_RG32UI                                      0x823CU
#define GL_RGB8                                        0x8051U
#define GL_RGB16                                       0x8054U
#define GL_RGBA4                                       0x8056U
#define GL_RGB5_A1                                     0x8057U
#define GL_RGBA8                                       0x8058U
#define GL_RGB10_A2                                    0x8059U
#define GL_RGBA16                                      0x805BU
#define GL_SRGB8                                       0x8C41U
#define GL_SRGB8_ALPHA8                                0x8C43U
#define GL_R11F_G11F_B10F                              0x8C3AU
#define GL_RGB9_E5                                     0x8C3DU
#define GL_RGBA32F                                     0x8814U
#define GL_RGB32F                                      0x8815U
#define GL_RGBA16F                                     0x881AU
#define GL_RGB16F                                      0x881BU
#define GL_RGBA32UI                                    0x8D70U
#define GL_RGB32UI                                     0x8D71U
#define GL_RGBA16UI                                    0x8D76U
#define GL_RGB16UI                                     0x8D77U
#define GL_RGBA8UI                                     0x8D7CU
#define GL_RGB8UI                                      0x8D7DU
#define GL_RGBA32I                                     0x8D82U
#define GL_RGB32I                                      0x8D83U
#define GL_RGBA16I                                     0x8D88U
#define GL_RGB16I                                      0x8D89U
#define GL_RGBA8I                                      0x8D8EU
#define GL_RGB8I                                       0x8D8FU
#define GL_DEPTH_COMPONENT16                           0x81A5U
#define GL_DEPTH_COMPONENT24                           0x81A6U
#define GL_DEPTH_COMPONENT32                           0x81A7U
#define GL_DEPTH_COMPONENT32F                          0x8CACU
#define GL_DEPTH24_STENCIL8                            0x88F0U
#define GL_DEPTH32F_STENCIL8                           0x8CADU
#define GL_RGB565                                      0x8D62U

/* Block-compressed internal formats */
#define GL_COMPRESSED_RGB_S3TC_DXT1_EXT                0x83F0U
#define GL_COMPRESSED_RGBA_S3TC_DXT1_EXT               0x83F1U
#define GL_COMPRESSED_RGBA_S3TC_DXT3_EXT               0x83F2U
#define GL_COMPRESSED_RGBA_S3TC_DXT5_EXT               0x83F3U
#define GL_COMPRESSED_SRGB_S3TC_DXT1_EXT               0x8C4CU
#define GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT         0x8C4DU
#define GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT3_EXT         0x8C4EU
#define GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT         0x8C4FU
#define GL_COMPRESSED_RED_RGTC1                        0x8DBBU
#define GL_COMPRESSED_SIGNED_RED_RGTC1                 0x8DBCU
#define GL_COMPRESSED_RG_RGTC2                         0x8DBDU
#define GL_COMPRESSED_SIGNED_RG_RGTC2                  0x8DBEU
#define GL_COMPRESSED_RGBA_BPTC_UNORM                  0x8E8CU
#define GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM            0x8E8DU
#define GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT            0x8E8EU
#define GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT          0x8E8FU
#define GL_COMPRESSED_R11_EAC                          0x9270U
#define GL_COMPRESSED_SIGNED_R11_EAC                   0x9271U
#define GL_COMPRESSED_RG11_EAC                         0x9272U
#define GL_COMPRESSED_SIGNED_RG11_EAC                  0x9273U
#define GL_COMPRESSED_RGB8_ETC2                        0x9274U
#define GL_COMPRESSED_SRGB8_ETC2                       0x9275U
#define GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2    0x9276U
#define GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2   0x9277U
#define GL_COMPRESSED_RGBA8_ETC2_EAC                   0x9278U
#define GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC            0x9279U
#define GL_COMPRESSED_RGBA_ASTC_4x4_KHR                0x93B0U
#define GL_COMPRESSED_RGBA_ASTC_5x4_KHR                0x93B1U
#define GL_COMPRESSED_RGBA_ASTC_5x5_KHR                0x93B2U
#define GL_COMPRESSED_RGBA_ASTC_6x5_KHR                0x93B3U
#define GL_COMPRESSED_RGBA_ASTC_6x6_KHR                0x93B4U
#define GL_COMPRESSED_RGBA_ASTC_8x5_KHR                0x93B5U
#define GL_COMPRESSED_RGBA_ASTC_8x6_KHR                0x93B6U
#define GL_COMPRESSED_RGBA_ASTC_8x8_KHR                0x93B7U
#define GL_COMPRESSED_RGBA_ASTC_10x5_KHR               0x93B8U
#define GL_COMPRESSED_RGBA_ASTC_10x6_KHR               0x93B9U
#define GL_COMPRESSED_RGBA_ASTC_10x8_KHR               0x93BAU
#define GL_COMPRESSED_RGBA_ASTC_10x10_KHR              0x93BBU
#define GL_COMPRESSED_RGBA_ASTC_12x10_KHR              0x93BCU
#define GL_COMPRESSED_RGBA_ASTC_12x12_KHR              0x93BDU
#define GL_COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR        0x93D0U
#define GL_COMPRESSED_SRGB8_ALPHA8_ASTC_12x12_KHR      0x93DDU

/* Function pointer types */
typedef void *(*pfn_eglGetProcAddress)(const char *);
typedef void *(*pfn_glXGetProcAddress)(const unsigned char *);
typedef EGLContext (*pfn_eglGetCurrentContext)(void);
typedef EGLContext (*pfn_eglCreateContext)(EGLDisplay, EGLConfig, EGLContext, const int *);
typedef EGLBoolean (*pfn_eglDestroyContext)(EGLDisplay, EGLContext);
typedef GLXContext (*pfn_glXGetCurrentContext)(void);
typedef GLXContext (*pfn_glXCreateContext)(void *, void *, GLXContext, int);
typedef GLXContext (*pfn_glXCreateNewContext)(void *, GLXFBConfig, int, GLXContext, int);
typedef GLXContext (*pfn_glXCreateContextAttribsARB)(void *, GLXFBConfig, GLXContext, int, const int *);
typedef void (*pfn_glXDestroyContext)(void *, GLXContext);
typedef GLenum (*pfn_glGetError)(void);
typedef void (*pfn_glGetIntegerv)(GLenum, GLint *);
typedef void (*pfn_glGetInteger64v)(GLenum, GLint64 *);
typedef void (*pfn_glGetTextureParameteriv)(GLuint, GLenum, GLint *);
typedef void (*pfn_glBufferData)(GLenum, GLsizeiptr, const void *, GLenum);
typedef void (*pfn_glNamedBufferData)(GLuint, GLsizeiptr, const void *, GLenum);
typedef void (*pfn_glBufferStorage)(GLenum, GLsizeiptr, const void *, GLbitfield);
typedef void (*pfn_glNamedBufferStorage)(GLuint, GLsizeiptr, const void *, GLbitfield);
typedef void (*pfn_glDeleteBuffers)(GLsizei, const GLuint *);
typedef void (*pfn_glTexImage2D)(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *);
typedef void (*pfn_glTexImage3D)(GLenum, GLint, GLint, GLsizei, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *);
typedef void (*pfn_glCopyTexImage2D)(GLenum, GLint, GLenum, GLint, GLint, GLsizei, GLsizei, GLint);
typedef void (*pfn_glTexImage2DMultisample)(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLboolean);
typedef void (*pfn_glTexImage3DMultisample)(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLsizei, GLboolean);
typedef void (*pfn_glCompressedTexImage2D)(GLenum, GLint, GLenum, GLsizei, GLsizei, GLint, GLsizei, const void *);
typedef void (*pfn_glCompressedTexImage3D)(GLenum, GLint, GLenum, GLsizei, GLsizei, GLsizei, GLint, GLsizei, const void *);
typedef void (*pfn_glTexStorage2D)(GLenum, GLsizei, GLenum, GLsizei, GLsizei);
typedef void (*pfn_glTexStorage3D)(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLsizei);
typedef void (*pfn_glTexStorage2DMultisample)(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLboolean);
typedef void (*pfn_glTexStorage3DMultisample)(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLsizei, GLboolean);
typedef void (*pfn_glTextureStorage2D)(GLuint, GLsizei, GLenum, GLsizei, GLsizei);
typedef void (*pfn_glTextureStorage3D)(GLuint, GLsizei, GLenum, GLsizei, GLsizei, GLsizei);
typedef void (*pfn_glTextureStorage2DMultisample)(GLuint, GLsizei, GLenum, GLsizei, GLsizei, GLboolean);
typedef void (*pfn_glTextureStorage3DMultisample)(GLuint, GLsizei, GLenum, GLsizei, GLsizei, GLsizei, GLboolean);
typedef void (*pfn_glDeleteTextures)(GLsizei, const GLuint *);
typedef void (*pfn_glRenderbufferStorage)(GLenum, GLenum, GLsizei, GLsizei);
typedef void (*pfn_glRenderbufferStorageMultisample)(GLenum, GLsizei, GLenum, GLsizei, GLsizei);
typedef void (*pfn_glNamedRenderbufferStorage)(GLuint, GLenum, GLsizei, GLsizei);
typedef void (*pfn_glNamedRenderbufferStorageMultisample)(GLuint, GLsizei, GLenum, GLsizei, GLsizei);
typedef void (*pfn_glDeleteRenderbuffers)(GLsizei, const GLuint *);
typedef void (*pfn_glFlush)(void);
typedef void (*pfn_glFinish)(void);
typedef void (*pfn_glDispatchCompute)(GLuint, GLuint, GLuint);
typedef void (*pfn_glDispatchComputeIndirect)(ptrdiff_t);
typedef EGLBoolean (*pfn_eglSwapBuffers)(EGLDisplay, EGLSurface);
typedef void (*pfn_glXSwapBuffers)(void *, GLXDrawable);

#define GL_LOAD_FN(var) __atomic_load_n(&(var), __ATOMIC_ACQUIRE)
#define GL_STORE_FN(var, val)                                           \
    do {                                                                \
        void *v__ = (void *)(val);                                      \
        if (v__ != NULL && !vgpu_is_self_addr(v__)) {                   \
            __atomic_store_n(&(var), (val), __ATOMIC_RELEASE);          \
        }                                                               \
    } while (0)

static __thread bool t_gl_oom_error = false;
static __thread int t_gl_in_proc_addr = 0;

/* Multi-context share-group tracking (prevents ID 1..N collisions across GL contexts) */
#define GL_MAX_CONTEXTS 1024

typedef struct {
    bool in_use;
    void *ctx;
    uint32_t share_group;
} gl_ctx_entry_t;

static pthread_mutex_t g_gl_ctx_lock = PTHREAD_MUTEX_INITIALIZER;
static gl_ctx_entry_t g_gl_contexts[GL_MAX_CONTEXTS];
static uint32_t g_next_share_group = 1;

static pfn_eglGetProcAddress g_real_eglGetProcAddress = NULL;
static pfn_glXGetProcAddress g_real_glXGetProcAddress = NULL;
static pfn_glXGetProcAddress g_real_glXGetProcAddressARB = NULL;
static pfn_eglGetCurrentContext g_real_eglGetCurrentContext = NULL;
static pfn_eglCreateContext g_real_eglCreateContext = NULL;
static pfn_eglDestroyContext g_real_eglDestroyContext = NULL;
static pfn_glXGetCurrentContext g_real_glXGetCurrentContext = NULL;
static pfn_glXCreateContext g_real_glXCreateContext = NULL;
static pfn_glXCreateNewContext g_real_glXCreateNewContext = NULL;
static pfn_glXCreateContextAttribsARB g_real_glXCreateContextAttribsARB = NULL;
static pfn_glXDestroyContext g_real_glXDestroyContext = NULL;
static pfn_glGetError g_real_glGetError = NULL;
static pfn_glGetIntegerv g_real_glGetIntegerv = NULL;
static pfn_glGetInteger64v g_real_glGetInteger64v = NULL;
static pfn_glGetTextureParameteriv g_real_glGetTextureParameteriv = NULL;
static pfn_glBufferData g_real_glBufferData = NULL;
static pfn_glNamedBufferData g_real_glNamedBufferData = NULL;
static pfn_glNamedBufferData g_real_glNamedBufferDataEXT = NULL;
static pfn_glBufferStorage g_real_glBufferStorage = NULL;
static pfn_glBufferStorage g_real_glBufferStorageEXT = NULL;
static pfn_glNamedBufferStorage g_real_glNamedBufferStorage = NULL;
static pfn_glNamedBufferStorage g_real_glNamedBufferStorageEXT = NULL;
static pfn_glDeleteBuffers g_real_glDeleteBuffers = NULL;
static pfn_glTexImage2D g_real_glTexImage2D = NULL;
static pfn_glTexImage3D g_real_glTexImage3D = NULL;
static pfn_glCopyTexImage2D g_real_glCopyTexImage2D = NULL;
static pfn_glTexImage2DMultisample g_real_glTexImage2DMultisample = NULL;
static pfn_glTexImage3DMultisample g_real_glTexImage3DMultisample = NULL;
static pfn_glCompressedTexImage2D g_real_glCompressedTexImage2D = NULL;
static pfn_glCompressedTexImage3D g_real_glCompressedTexImage3D = NULL;
static pfn_glTexStorage2D g_real_glTexStorage2D = NULL;
static pfn_glTexStorage2D g_real_glTexStorage2DEXT = NULL;
static pfn_glTexStorage3D g_real_glTexStorage3D = NULL;
static pfn_glTexStorage3D g_real_glTexStorage3DEXT = NULL;
static pfn_glTexStorage2DMultisample g_real_glTexStorage2DMultisample = NULL;
static pfn_glTexStorage3DMultisample g_real_glTexStorage3DMultisample = NULL;
static pfn_glTextureStorage2D g_real_glTextureStorage2D = NULL;
static pfn_glTextureStorage3D g_real_glTextureStorage3D = NULL;
static pfn_glTextureStorage2DMultisample g_real_glTextureStorage2DMultisample = NULL;
static pfn_glTextureStorage3DMultisample g_real_glTextureStorage3DMultisample = NULL;
static pfn_glDeleteTextures g_real_glDeleteTextures = NULL;
static pfn_glRenderbufferStorage g_real_glRenderbufferStorage = NULL;
static pfn_glRenderbufferStorageMultisample g_real_glRenderbufferStorageMultisample = NULL;
static pfn_glNamedRenderbufferStorage g_real_glNamedRenderbufferStorage = NULL;
static pfn_glNamedRenderbufferStorageMultisample g_real_glNamedRenderbufferStorageMultisample = NULL;
static pfn_glDeleteRenderbuffers g_real_glDeleteRenderbuffers = NULL;
static pfn_glFlush g_real_glFlush = NULL;
static pfn_glFinish g_real_glFinish = NULL;
static pfn_glDispatchCompute g_real_glDispatchCompute = NULL;
static pfn_glDispatchComputeIndirect g_real_glDispatchComputeIndirect = NULL;
static pfn_eglSwapBuffers g_real_eglSwapBuffers = NULL;
static pfn_glXSwapBuffers g_real_glXSwapBuffers = NULL;

void vgpu_gl_fork_prepare(void) {
    pthread_mutex_lock(&g_gl_ctx_lock);
}

void vgpu_gl_fork_parent(void) {
    pthread_mutex_unlock(&g_gl_ctx_lock);
}

/* Internal immutable-storage tracking (avoids GL_INVALID_ENUM on GLES 2.0/3.x & GL < 4.4) */
#define GL_IMM_TABLE_SIZE 65536U
static uint64_t g_gl_imm_bufs[GL_IMM_TABLE_SIZE];
static uint64_t g_gl_imm_texs[GL_IMM_TABLE_SIZE];
static uint32_t g_gl_imm_buf_count = 0;
static uint32_t g_gl_imm_tex_count = 0;

static inline uint32_t gl_imm_hash(uint64_t key) {
    return (uint32_t)((key * 11400714819323198485ULL) >> 48) & (GL_IMM_TABLE_SIZE - 1U);
}

static bool gl_imm_has(const uint64_t *table, uint64_t key) {
    if (key == 0) return false;
    bool found = false;
    pthread_mutex_lock(&g_gl_ctx_lock);
    uint32_t start = gl_imm_hash(key);
    for (uint32_t i = 0; i < GL_IMM_TABLE_SIZE; i++) {
        uint64_t v = table[(start + i) & (GL_IMM_TABLE_SIZE - 1U)];
        if (v == 0) break;
        if (v == key) { found = true; break; }
    }
    pthread_mutex_unlock(&g_gl_ctx_lock);
    return found;
}

static void gl_imm_mark(uint64_t *table, uint32_t *count, uint64_t key) {
    if (key == 0) return;
    pthread_mutex_lock(&g_gl_ctx_lock);
    uint32_t start = gl_imm_hash(key);
    for (uint32_t i = 0; i < GL_IMM_TABLE_SIZE; i++) {
        uint32_t pos = (start + i) & (GL_IMM_TABLE_SIZE - 1U);
        if (table[pos] == key) {
            break;
        }
        if (table[pos] == 0) {
            /* Always preserve at least one 0 sentinel slot so probe/delete loops terminate */
            if (*count < GL_IMM_TABLE_SIZE - 1U) {
                table[pos] = key;
                (*count)++;
            }
            break;
        }
    }
    pthread_mutex_unlock(&g_gl_ctx_lock);
}

static void gl_imm_clear_locked(uint64_t *table, uint32_t *count, uint64_t key) {
    if (key == 0) return;
    uint32_t start = gl_imm_hash(key);
    for (uint32_t i = 0; i < GL_IMM_TABLE_SIZE; i++) {
        uint32_t pos = (start + i) & (GL_IMM_TABLE_SIZE - 1U);
        if (table[pos] == 0) return;
        if (table[pos] == key) {
            /* Backward-shift deletion preserving open-addressing probe chain */
            uint32_t hole = pos;
            uint32_t cur = (hole + 1U) & (GL_IMM_TABLE_SIZE - 1U);
            while (cur != pos && table[cur] != 0) {
                uint32_t home = gl_imm_hash(table[cur]);
                uint32_t dist_cur = (cur - home) & (GL_IMM_TABLE_SIZE - 1U);
                uint32_t dist_hole = (hole - home) & (GL_IMM_TABLE_SIZE - 1U);
                if (dist_hole < dist_cur) {
                    table[hole] = table[cur];
                    hole = cur;
                }
                cur = (cur + 1U) & (GL_IMM_TABLE_SIZE - 1U);
            }
            table[hole] = 0;
            if (*count > 0) {
                (*count)--;
            }
            return;
        }
    }
}

static void gl_imm_clear(uint64_t *table, uint32_t *count, uint64_t key) {
    if (key == 0) return;
    pthread_mutex_lock(&g_gl_ctx_lock);
    gl_imm_clear_locked(table, count, key);
    pthread_mutex_unlock(&g_gl_ctx_lock);
}

static void gl_imm_clear_group(uint64_t *table, uint32_t *count, uint64_t prefix, uint64_t mask) {
    pthread_mutex_lock(&g_gl_ctx_lock);
    for (uint32_t i = 0; i < GL_IMM_TABLE_SIZE; ) {
        if (table[i] != 0 && (table[i] & mask) == prefix) {
            gl_imm_clear_locked(table, count, table[i]);
            continue;
        }
        i++;
    }
    pthread_mutex_unlock(&g_gl_ctx_lock);
}

void vgpu_gl_fork_child(void) {
    pthread_mutex_init(&g_gl_ctx_lock, NULL);
    memset(g_gl_contexts, 0, sizeof(g_gl_contexts));
    memset(g_gl_imm_bufs, 0, sizeof(g_gl_imm_bufs));
    memset(g_gl_imm_texs, 0, sizeof(g_gl_imm_texs));
    g_gl_imm_buf_count = 0;
    g_gl_imm_tex_count = 0;
    g_next_share_group = 1;
    t_gl_oom_error = false;
    t_gl_in_proc_addr = 0;
}

/* Core GL / GLES query & usage constants */
#define GL_VERSION                      0x1F02
#define GL_TEXTURE_WIDTH                0x1000
#define GL_TEXTURE_HEIGHT               0x1001
#define GL_TEXTURE_INTERNAL_FORMAT      0x1003
#define GL_TEXTURE_DEPTH                0x8071
#define GL_TEXTURE_SAMPLES              0x9106
#define GL_TEXTURE_1D_ARRAY             0x8C18
#define GL_TEXTURE_BINDING_1D_ARRAY     0x8C1C
#define GL_QUERY_BUFFER                 0x9192
#define GL_QUERY_BUFFER_BINDING         0x9193
#define GL_PARAMETER_BUFFER             0x80EE
#define GL_PARAMETER_BUFFER_BINDING     0x80EF
#define GL_BUFFER_SIZE                  0x8764
#define GL_BUFFER_IMMUTABLE_STORAGE     0x821F
#define GL_TEXTURE_IMMUTABLE_FORMAT     0x912F
#define GL_RENDERBUFFER_WIDTH           0x8D42
#define GL_RENDERBUFFER_HEIGHT          0x8D43
#define GL_RENDERBUFFER_INTERNAL_FORMAT 0x8D44
#define GL_RENDERBUFFER_SAMPLES         0x8CAB
#define GL_STREAM_DRAW                  0x88E0
#define GL_STREAM_READ                  0x88E1
#define GL_STREAM_COPY                  0x88E2
#define GL_STATIC_DRAW                  0x88E4
#define GL_STATIC_READ                  0x88E5
#define GL_STATIC_COPY                  0x88E6
#define GL_DYNAMIC_DRAW                 0x88E8
#define GL_DYNAMIC_READ                 0x88E9
#define GL_DYNAMIC_COPY                 0x88EA
#define GL_BUFFER_STORAGE_VALID_FLAGS   0x03C3U

typedef const unsigned char *(*pfn_glGetString)(GLenum);
typedef void (*pfn_glGetBufferParameteriv)(GLenum, GLenum, GLint *);
typedef void (*pfn_glGetBufferParameteri64v)(GLenum, GLenum, GLint64 *);
typedef void (*pfn_glGetNamedBufferParameteriv)(GLuint, GLenum, GLint *);
typedef void (*pfn_glGetNamedBufferParameteri64v)(GLuint, GLenum, GLint64 *);
typedef void (*pfn_glGetTexParameteriv)(GLenum, GLenum, GLint *);
typedef void (*pfn_glGetTexLevelParameteriv)(GLenum, GLint, GLenum, GLint *);
typedef void (*pfn_glGetRenderbufferParameteriv)(GLenum, GLenum, GLint *);
typedef void (*pfn_glGetNamedRenderbufferParameteriv)(GLuint, GLenum, GLint *);

static pfn_glGetString g_real_glGetString = NULL;
static pfn_glGetBufferParameteriv g_real_glGetBufferParameteriv = NULL;
static pfn_glGetBufferParameteri64v g_real_glGetBufferParameteri64v = NULL;
static pfn_glGetNamedBufferParameteriv g_real_glGetNamedBufferParameteriv = NULL;
static pfn_glGetNamedBufferParameteriv g_real_glGetNamedBufferParameterivEXT = NULL;
static pfn_glGetNamedBufferParameteri64v g_real_glGetNamedBufferParameteri64v = NULL;
static pfn_glGetTexParameteriv g_real_glGetTexParameteriv = NULL;
static pfn_glGetTexLevelParameteriv g_real_glGetTexLevelParameteriv = NULL;
static pfn_glGetRenderbufferParameteriv g_real_glGetRenderbufferParameteriv = NULL;
static pfn_glGetNamedRenderbufferParameteriv g_real_glGetNamedRenderbufferParameteriv = NULL;

static void *resolve_gl_symbol(const char *name) {
    void *sym = vgpu_raw_dlsym(RTLD_NEXT, name);
    if (sym != NULL && !vgpu_is_self_addr(sym)) {
        return sym;
    }
    bool is_glx = (strncmp(name, "glX", 3) == 0);
    bool is_egl = (strncmp(name, "egl", 3) == 0);

    /* Never pass glX* names to eglGetProcAddress: libglvnd synthesizes a non-NULL noop stub */
    if (!is_glx) {
        pfn_eglGetProcAddress egl_gpa = GL_LOAD_FN(g_real_eglGetProcAddress);
        if (egl_gpa == NULL) {
            egl_gpa = (pfn_eglGetProcAddress)vgpu_raw_dlsym(RTLD_NEXT, "eglGetProcAddress");
            if (egl_gpa != NULL) GL_STORE_FN(g_real_eglGetProcAddress, egl_gpa);
        }
        if (egl_gpa != NULL && t_gl_in_proc_addr == 0) {
            t_gl_in_proc_addr++;
            sym = egl_gpa(name);
            t_gl_in_proc_addr--;
            if (sym != NULL && !vgpu_is_self_addr(sym)) {
                return sym;
            }
        }
    }
    /* Never pass egl* names to glXGetProcAddress* */
    if (!is_egl) {
        pfn_glXGetProcAddress glx_gpa = GL_LOAD_FN(g_real_glXGetProcAddress);
        if (glx_gpa == NULL) {
            glx_gpa = (pfn_glXGetProcAddress)vgpu_raw_dlsym(RTLD_NEXT, "glXGetProcAddress");
            if (glx_gpa != NULL) GL_STORE_FN(g_real_glXGetProcAddress, glx_gpa);
        }
        if (glx_gpa != NULL && t_gl_in_proc_addr == 0) {
            t_gl_in_proc_addr++;
            sym = glx_gpa((const unsigned char *)name);
            t_gl_in_proc_addr--;
            if (sym != NULL && !vgpu_is_self_addr(sym)) {
                return sym;
            }
        }
        pfn_glXGetProcAddress glx_gpa_arb = GL_LOAD_FN(g_real_glXGetProcAddressARB);
        if (glx_gpa_arb == NULL) {
            glx_gpa_arb = (pfn_glXGetProcAddress)vgpu_raw_dlsym(RTLD_NEXT, "glXGetProcAddressARB");
            if (glx_gpa_arb != NULL) GL_STORE_FN(g_real_glXGetProcAddressARB, glx_gpa_arb);
        }
        if (glx_gpa_arb != NULL && t_gl_in_proc_addr == 0) {
            t_gl_in_proc_addr++;
            sym = glx_gpa_arb((const unsigned char *)name);
            t_gl_in_proc_addr--;
            if (sym != NULL && !vgpu_is_self_addr(sym)) {
                return sym;
            }
        }
    }
    return NULL;
}

#define ENSURE_GL_FN(field, type, name)                                 \
    ({                                                                  \
        type fn__ = GL_LOAD_FN(field);                                  \
        if (fn__ == NULL) {                                             \
            fn__ = (type)resolve_gl_symbol(name);                       \
            if (fn__ != NULL) {                                         \
                GL_STORE_FN(field, fn__);                               \
            }                                                           \
        }                                                               \
        fn__;                                                           \
    })

/* Context / share-group helpers */

static uint32_t alloc_share_group_locked(void) {
    uint32_t id = g_next_share_group++;
    if (id == 0 || id >= 0xFFFFFFU) {
        g_next_share_group = 2;
        id = 1;
    }
    return id;
}

static void gl_register_context(void *ctx, void *share_ctx) {
    if (ctx == NULL) return;
    pthread_mutex_lock(&g_gl_ctx_lock);
    uint32_t group = 0;
    if (share_ctx != NULL) {
        for (int i = 0; i < GL_MAX_CONTEXTS; i++) {
            if (g_gl_contexts[i].in_use && g_gl_contexts[i].ctx == share_ctx) {
                group = g_gl_contexts[i].share_group;
                break;
            }
        }
    }
    if (group == 0) {
        group = alloc_share_group_locked();
    }
    int slot = -1;
    for (int i = 0; i < GL_MAX_CONTEXTS; i++) {
        if (g_gl_contexts[i].in_use && g_gl_contexts[i].ctx == ctx) {
            slot = i;
            break;
        }
        if (!g_gl_contexts[i].in_use && slot < 0) {
            slot = i;
        }
    }
    if (slot >= 0) {
        g_gl_contexts[slot].in_use = true;
        g_gl_contexts[slot].ctx = ctx;
        g_gl_contexts[slot].share_group = group;
    }
    pthread_mutex_unlock(&g_gl_ctx_lock);
}

static bool gl_detach_context(void *ctx, uint32_t *group_out, bool *was_last_out) {
    *group_out = 0;
    *was_last_out = false;
    if (ctx == NULL) return false;
    bool detached = false;
    pthread_mutex_lock(&g_gl_ctx_lock);
    for (int i = 0; i < GL_MAX_CONTEXTS; i++) {
        if (g_gl_contexts[i].in_use && g_gl_contexts[i].ctx == ctx) {
            uint32_t grp = g_gl_contexts[i].share_group;
            g_gl_contexts[i].in_use = false;
            g_gl_contexts[i].ctx = NULL;
            g_gl_contexts[i].share_group = 0;
            bool others = false;
            for (int j = 0; j < GL_MAX_CONTEXTS; j++) {
                if (g_gl_contexts[j].in_use && g_gl_contexts[j].share_group == grp) {
                    others = true;
                    break;
                }
            }
            *group_out = grp;
            *was_last_out = !others;
            detached = true;
            break;
        }
    }
    pthread_mutex_unlock(&g_gl_ctx_lock);
    return detached;
}

static void gl_restore_context(void *ctx, uint32_t group) {
    if (ctx == NULL || group == 0) return;
    pthread_mutex_lock(&g_gl_ctx_lock);
    for (int i = 0; i < GL_MAX_CONTEXTS; i++) {
        if (!g_gl_contexts[i].in_use) {
            g_gl_contexts[i].in_use = true;
            g_gl_contexts[i].ctx = ctx;
            g_gl_contexts[i].share_group = group;
            break;
        }
    }
    pthread_mutex_unlock(&g_gl_ctx_lock);
}

static void gl_release_share_group(uint32_t dead_group) {
    if (dead_group != 0) {
        uint64_t prefix32 = ((uint64_t)dead_group) << 32;
        uint64_t prefix40 = ((uint64_t)(dead_group & 0xFFFFFFU)) << 40;
        gl_imm_clear_group(g_gl_imm_bufs, &g_gl_imm_buf_count, prefix32, 0xFFFFFFFF00000000ULL);
        gl_imm_clear_group(g_gl_imm_texs, &g_gl_imm_tex_count, prefix32, 0xFFFFFFFF00000000ULL);
        vgpu_release_key_prefix(prefix32, 0xFFFFFFFF00000000ULL, VGPU_KIND_GL_BUFFER);
        vgpu_release_key_prefix(prefix32, 0xFFFFFFFF00000000ULL, VGPU_KIND_GL_RENDERBUFFER);
        vgpu_release_key_prefix(prefix40, 0xFFFFFF0000000000ULL, VGPU_KIND_GL_TEXTURE);
    }
}

static void gl_unregister_context(void *ctx) {
    uint32_t grp = 0;
    bool was_last = false;
    if (gl_detach_context(ctx, &grp, &was_last) && was_last) {
        gl_release_share_group(grp);
    }
}

/*
 * Resolve EGL/GLX context getters strictly from loaded libraries via dlsym /
 * dlopen(RTLD_NOLOAD), NEVER via eglGetProcAddress/glXGetProcAddress (which
 * under libglvnd returns non-NULL dispatch stubs for nonexistent glX* names).
 */
static void *resolve_noload_sym(const char *const *libs, const char *sym_name) {
    void *p = vgpu_raw_dlsym(RTLD_NEXT, sym_name);
    if (p != NULL && !vgpu_is_self_addr(p)) {
        return p;
    }
    for (int i = 0; libs[i] != NULL; i++) {
        void *h = dlopen(libs[i], RTLD_LAZY | RTLD_NOLOAD);
        if (h == NULL) {
            continue;
        }
        p = vgpu_raw_dlsym(h, sym_name);
        dlclose(h);
        if (p != NULL && !vgpu_is_self_addr(p)) {
            return p;
        }
    }
    return NULL;
}

static void *gl_current_context(void) {
    /* Fast path: check already-cached context getters first */
    pfn_glXGetCurrentContext glx_cur = GL_LOAD_FN(g_real_glXGetCurrentContext);
    if (glx_cur != NULL) {
        void *c = glx_cur();
        if (c != NULL) return c;
    }
    pfn_eglGetCurrentContext egl_cur = GL_LOAD_FN(g_real_eglGetCurrentContext);
    if (egl_cur != NULL) {
        void *c = egl_cur();
        if (c != NULL) return c;
    }

    if (glx_cur == NULL) {
        static const char *const glx_libs[] = {"libGLX.so.0", "libGL.so.1", NULL};
        void *p = resolve_noload_sym(glx_libs, "glXGetCurrentContext");
        if (p != NULL) {
            glx_cur = (pfn_glXGetCurrentContext)p;
            GL_STORE_FN(g_real_glXGetCurrentContext, glx_cur);
            void *c = glx_cur();
            if (c != NULL) return c;
        }
    }
    if (egl_cur == NULL) {
        static const char *const egl_libs[] = {"libEGL.so.1", "libEGL.so", NULL};
        void *p = resolve_noload_sym(egl_libs, "eglGetCurrentContext");
        if (p != NULL) {
            egl_cur = (pfn_eglGetCurrentContext)p;
            GL_STORE_FN(g_real_eglGetCurrentContext, egl_cur);
            void *c = egl_cur();
            if (c != NULL) return c;
        }
    }
    return NULL;
}

static uint32_t gl_current_share_group(void) {
    void *ctx = gl_current_context();
    if (ctx == NULL) {
        return 0;
    }
    pthread_mutex_lock(&g_gl_ctx_lock);
    int free_slot = -1;
    for (int i = 0; i < GL_MAX_CONTEXTS; i++) {
        if (g_gl_contexts[i].in_use && g_gl_contexts[i].ctx == ctx) {
            uint32_t grp = g_gl_contexts[i].share_group;
            pthread_mutex_unlock(&g_gl_ctx_lock);
            return grp;
        }
        if (!g_gl_contexts[i].in_use && free_slot < 0) {
            free_slot = i;
        }
    }
    uint32_t grp = alloc_share_group_locked();
    if (free_slot >= 0) {
        g_gl_contexts[free_slot].in_use = true;
        g_gl_contexts[free_slot].ctx = ctx;
        g_gl_contexts[free_slot].share_group = grp;
    }
    pthread_mutex_unlock(&g_gl_ctx_lock);
    return grp;
}

static inline uint64_t gl_buf_key(uint32_t group, GLuint id) {
    return (((uint64_t)group) << 32) | (uint64_t)id;
}

static inline uint64_t gl_tex_owner(uint32_t group, GLuint tex_id) {
    return (((uint64_t)group) << 32) | (uint64_t)tex_id;
}

static inline uint64_t gl_tex_key(uint32_t group, GLuint tex_id, uint32_t sub_key) {
    return (((uint64_t)(group & 0xFFFFFFU)) << 40) |
           (((uint64_t)(tex_id & 0xFFFFFFU)) << 16) |
           (uint64_t)(sub_key & 0xFFFFU);
}

static GLuint gl_bound_object(GLenum binding_enum) {
    if (binding_enum == 0) {
        return 0;
    }
    pfn_glGetIntegerv fn = ENSURE_GL_FN(g_real_glGetIntegerv, pfn_glGetIntegerv, "glGetIntegerv");
    if (fn == NULL) {
        return 0;
    }
    GLint id = 0;
    fn(binding_enum, &id);
    return (id > 0) ? (GLuint)id : 0;
}

static GLenum gl_dsa_texture_target(GLuint texture, GLenum fallback) {
    pfn_glGetTextureParameteriv fn = ENSURE_GL_FN(g_real_glGetTextureParameteriv, pfn_glGetTextureParameteriv, "glGetTextureParameteriv");
    if (fn == NULL || texture == 0) {
        return fallback;
    }
    GLint target = 0;
    fn(texture, GL_TEXTURE_TARGET, &target);
    return (target > 0) ? (GLenum)target : fallback;
}

static GLenum buffer_binding_for_target(GLenum target) {
    switch (target) {
        case GL_ARRAY_BUFFER:              return GL_ARRAY_BUFFER_BINDING;
        case GL_ELEMENT_ARRAY_BUFFER:      return GL_ELEMENT_ARRAY_BUFFER_BINDING;
        case GL_PIXEL_PACK_BUFFER:         return GL_PIXEL_PACK_BUFFER_BINDING;
        case GL_PIXEL_UNPACK_BUFFER:       return GL_PIXEL_UNPACK_BUFFER_BINDING;
        case GL_UNIFORM_BUFFER:            return GL_UNIFORM_BUFFER_BINDING;
        case GL_TEXTURE_BUFFER:            return GL_TEXTURE_BUFFER_BINDING;
        case GL_TRANSFORM_FEEDBACK_BUFFER: return GL_TRANSFORM_FEEDBACK_BUFFER_BINDING;
        case GL_COPY_READ_BUFFER:          return GL_COPY_READ_BUFFER;
        case GL_COPY_WRITE_BUFFER:         return GL_COPY_WRITE_BUFFER;
        case GL_DRAW_INDIRECT_BUFFER:      return GL_DRAW_INDIRECT_BUFFER_BINDING;
        case GL_SHADER_STORAGE_BUFFER:     return GL_SHADER_STORAGE_BUFFER_BINDING;
        case GL_DISPATCH_INDIRECT_BUFFER:  return GL_DISPATCH_INDIRECT_BUFFER_BINDING;
        case GL_ATOMIC_COUNTER_BUFFER:     return GL_ATOMIC_COUNTER_BUFFER_BINDING;
        case GL_QUERY_BUFFER:              return GL_QUERY_BUFFER_BINDING;
        case GL_PARAMETER_BUFFER:          return GL_PARAMETER_BUFFER_BINDING;
        default:                           return 0;
    }
}

static GLenum texture_binding_for_target(GLenum target) {
    switch (target) {
        case GL_TEXTURE_2D:                   return GL_TEXTURE_BINDING_2D;
        case GL_TEXTURE_3D:                   return GL_TEXTURE_BINDING_3D;
        case GL_TEXTURE_RECTANGLE:            return GL_TEXTURE_BINDING_RECTANGLE;
        case GL_TEXTURE_1D_ARRAY:             return GL_TEXTURE_BINDING_1D_ARRAY;
        case GL_TEXTURE_CUBE_MAP:             return GL_TEXTURE_BINDING_CUBE_MAP;
        case GL_TEXTURE_2D_ARRAY:             return GL_TEXTURE_BINDING_2D_ARRAY;
        case GL_TEXTURE_CUBE_MAP_ARRAY:       return GL_TEXTURE_BINDING_CUBE_MAP_ARRAY;
        case GL_TEXTURE_2D_MULTISAMPLE:       return GL_TEXTURE_BINDING_2D_MULTISAMPLE;
        case GL_TEXTURE_2D_MULTISAMPLE_ARRAY: return GL_TEXTURE_BINDING_2D_MULTISAMPLE_ARRAY;
        default:
            if (target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z) {
                return GL_TEXTURE_BINDING_CUBE_MAP;
            }
            return 0;
    }
}

/* Returns true and populates block dimensions & block byte size for compressed formats */
static bool gl_compressed_block_info(GLenum internalformat, uint64_t *bw, uint64_t *bh, uint64_t *block_bytes) {
    switch (internalformat) {
        case GL_COMPRESSED_RGB_S3TC_DXT1_EXT:
        case GL_COMPRESSED_RGBA_S3TC_DXT1_EXT:
        case GL_COMPRESSED_SRGB_S3TC_DXT1_EXT:
        case GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT:
        case GL_COMPRESSED_RED_RGTC1:
        case GL_COMPRESSED_SIGNED_RED_RGTC1:
        case GL_COMPRESSED_R11_EAC:
        case GL_COMPRESSED_SIGNED_R11_EAC:
        case GL_COMPRESSED_RGB8_ETC2:
        case GL_COMPRESSED_SRGB8_ETC2:
        case GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2:
        case GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2:
            *bw = 4; *bh = 4; *block_bytes = 8;
            return true;
        case GL_COMPRESSED_RGBA_S3TC_DXT3_EXT:
        case GL_COMPRESSED_RGBA_S3TC_DXT5_EXT:
        case GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT3_EXT:
        case GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT:
        case GL_COMPRESSED_RG_RGTC2:
        case GL_COMPRESSED_SIGNED_RG_RGTC2:
        case GL_COMPRESSED_RGBA_BPTC_UNORM:
        case GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM:
        case GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT:
        case GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT:
        case GL_COMPRESSED_RG11_EAC:
        case GL_COMPRESSED_SIGNED_RG11_EAC:
        case GL_COMPRESSED_RGBA8_ETC2_EAC:
        case GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC:
            *bw = 4; *bh = 4; *block_bytes = 16;
            return true;
        default:
            break;
    }
    /* ASTC 2D formats (0x93B0..0x93BD and sRGB 0x93D0..0x93DD): always 16 bytes per block */
    GLenum astc = internalformat;
    if (astc >= GL_COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR && astc <= GL_COMPRESSED_SRGB8_ALPHA8_ASTC_12x12_KHR) {
        astc = astc - (GL_COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR - GL_COMPRESSED_RGBA_ASTC_4x4_KHR);
    }
    switch (astc) {
        case GL_COMPRESSED_RGBA_ASTC_4x4_KHR:   *bw = 4;  *bh = 4;  *block_bytes = 16; return true;
        case GL_COMPRESSED_RGBA_ASTC_5x4_KHR:   *bw = 5;  *bh = 4;  *block_bytes = 16; return true;
        case GL_COMPRESSED_RGBA_ASTC_5x5_KHR:   *bw = 5;  *bh = 5;  *block_bytes = 16; return true;
        case GL_COMPRESSED_RGBA_ASTC_6x5_KHR:   *bw = 6;  *bh = 5;  *block_bytes = 16; return true;
        case GL_COMPRESSED_RGBA_ASTC_6x6_KHR:   *bw = 6;  *bh = 6;  *block_bytes = 16; return true;
        case GL_COMPRESSED_RGBA_ASTC_8x5_KHR:   *bw = 8;  *bh = 5;  *block_bytes = 16; return true;
        case GL_COMPRESSED_RGBA_ASTC_8x6_KHR:   *bw = 8;  *bh = 6;  *block_bytes = 16; return true;
        case GL_COMPRESSED_RGBA_ASTC_8x8_KHR:   *bw = 8;  *bh = 8;  *block_bytes = 16; return true;
        case GL_COMPRESSED_RGBA_ASTC_10x5_KHR:  *bw = 10; *bh = 5;  *block_bytes = 16; return true;
        case GL_COMPRESSED_RGBA_ASTC_10x6_KHR:  *bw = 10; *bh = 6;  *block_bytes = 16; return true;
        case GL_COMPRESSED_RGBA_ASTC_10x8_KHR:  *bw = 10; *bh = 8;  *block_bytes = 16; return true;
        case GL_COMPRESSED_RGBA_ASTC_10x10_KHR: *bw = 10; *bh = 10; *block_bytes = 16; return true;
        case GL_COMPRESSED_RGBA_ASTC_12x10_KHR: *bw = 12; *bh = 10; *block_bytes = 16; return true;
        case GL_COMPRESSED_RGBA_ASTC_12x12_KHR: *bw = 12; *bh = 12; *block_bytes = 16; return true;
        default:
            return false;
    }
}

static uint64_t gl_bytes_per_pixel(GLenum internalformat, GLenum format, GLenum type) {
    switch (internalformat) {
        case GL_R8: case GL_R8I: case GL_R8UI:
        case 0x8F94: /* GL_R8_SNORM */
        case 0x2A10: /* GL_R3_G3_B2 */ case 0x8055: /* GL_RGBA2 */
        case 0x8D46: /* STENCIL_INDEX1 */ case 0x8D47: /* STENCIL_INDEX4 */ case 0x8D48: /* STENCIL_INDEX8 */
            return 1;
        case GL_R16: case GL_R16F: case GL_R16I: case GL_R16UI: case 0x8F98: /* GL_R16_SNORM */
        case GL_RG8: case GL_RG8I: case GL_RG8UI: case 0x8F95: /* GL_RG8_SNORM */
        case GL_RGBA4: case GL_RGB5_A1: case GL_RGB565:
        case 0x804F: /* GL_RGB4 */ case 0x8050: /* GL_RGB5 */
        case GL_DEPTH_COMPONENT16: case 0x8D49: /* STENCIL_INDEX16 */
            return 2;
        case GL_RGB8: case GL_SRGB8: case GL_RGB8I: case GL_RGB8UI: case 0x8F96: /* GL_RGB8_SNORM */
            return 4; /* Hardware pads 24-bit RGB to 32-bit in VRAM */
        case GL_R32F: case GL_R32I: case GL_R32UI:
        case GL_RG16: case GL_RG16F: case GL_RG16I: case GL_RG16UI: case 0x8F99: /* GL_RG16_SNORM */
        case GL_RGBA8: case GL_SRGB8_ALPHA8: case GL_RGBA8I: case GL_RGBA8UI: case 0x8F97: /* GL_RGBA8_SNORM */
        case 0x93A1: /* GL_BGRA8_EXT */ case 0x8052: /* GL_RGB10 */
        case GL_RGB10_A2: case 0x906F: /* GL_RGB10_A2UI */ case GL_R11F_G11F_B10F: case GL_RGB9_E5:
        case GL_DEPTH_COMPONENT24: case GL_DEPTH_COMPONENT32: case GL_DEPTH_COMPONENT32F:
        case GL_DEPTH24_STENCIL8:
            return 4;
        case GL_RG32F: case GL_RG32I: case GL_RG32UI:
        case GL_RGB16: case GL_RGB16F: case GL_RGB16I: case GL_RGB16UI: case 0x8F9A: /* GL_RGB16_SNORM */
        case GL_RGBA16: case GL_RGBA16F: case GL_RGBA16I: case GL_RGBA16UI: case 0x8F9B: /* GL_RGBA16_SNORM */
        case 0x8053: /* GL_RGB12 */ case 0x805A: /* GL_RGBA12 */
        case GL_DEPTH32F_STENCIL8:
            return 8;
        case GL_RGB32F: case GL_RGB32I: case GL_RGB32UI:
        case GL_RGBA32F: case GL_RGBA32I: case GL_RGBA32UI:
            return 16;
        default:
            break;
    }

    /* Prioritize storage internalformat over client upload format */
    GLenum effective_fmt = (internalformat != 0) ? internalformat : format;
    if (effective_fmt == GL_DEPTH_STENCIL) {
        return (type == 0x8DAD /* GL_FLOAT_32_UNSIGNED_INT_24_8_REV */) ? 8 : 4;
    }
    if (effective_fmt == GL_DEPTH_COMPONENT) {
        if (type == GL_SHORT || type == GL_UNSIGNED_SHORT || type == GL_HALF_FLOAT || type == 0x8D61) {
            return 2;
        }
        return 4;
    }
    /* Generic Desktop GL compressed internal formats (pre-call estimate before driver picks block format) */
    if (effective_fmt == 0x8225 /* GL_COMPRESSED_RED */ || effective_fmt == 0x8226 /* GL_COMPRESSED_RG */ ||
        effective_fmt == 0x84ED /* GL_COMPRESSED_RGB */ || effective_fmt == 0x84EE /* GL_COMPRESSED_RGBA */ ||
        effective_fmt == 0x8C48 /* GL_COMPRESSED_SRGB */ || effective_fmt == 0x8C49 /* GL_COMPRESSED_SRGB_ALPHA */) {
        return 1;
    }

    uint64_t comps = 4;
    switch (effective_fmt) {
        case 1: case GL_RED: case GL_ALPHA: case GL_LUMINANCE: case 0x1901 /* GL_STENCIL_INDEX */:
            comps = 1; break;
        case 2: case GL_RG: case GL_LUMINANCE_ALPHA:
            comps = 2; break;
        case 3: case GL_RGB: case GL_BGR: case 0x8C40 /* GL_SRGB */:
            comps = 4; break; /* Padded to 4 channels on GPU */
        case 4: case GL_RGBA: case GL_BGRA: case 0x8C42 /* GL_SRGB_ALPHA */:
            comps = 4; break;
        default:
            comps = 4; break;
    }
    uint64_t comp_size = 1;
    switch (type) {
        case GL_BYTE: case GL_UNSIGNED_BYTE:
            comp_size = 1; break;
        case GL_SHORT: case GL_UNSIGNED_SHORT: case GL_HALF_FLOAT: case 0x8D61 /* HALF_FLOAT_OES */:
            comp_size = 2; break;
        case GL_INT: case GL_UNSIGNED_INT: case GL_FLOAT:
            comp_size = 4; break;
        default:
            comp_size = 1; break;
    }
    return comps * comp_size;
}

static uint64_t gl_texture_storage_bytes(GLenum target, GLsizei levels, GLenum internalformat,
                                         GLsizei width, GLsizei height, GLsizei depth, GLsizei samples) {
    if (width <= 0 || height <= 0 || depth <= 0 || levels <= 0) {
        return 0;
    }
    if (levels > 32) {
        levels = 32; /* Max mip levels for 32-bit GLsizei */
    }
    uint64_t bw = 1, bh = 1, block_bytes = 0;
    bool compressed = gl_compressed_block_info(internalformat, &bw, &bh, &block_bytes);
    uint64_t bpp = compressed ? 0ULL : gl_bytes_per_pixel(internalformat, 0, 0);
    uint64_t mult = (samples > 1) ? (uint64_t)samples : 1ULL;
    uint64_t faces = (target == GL_TEXTURE_CUBE_MAP) ? 6ULL : 1ULL;
    uint64_t total = 0;
    uint64_t w = (uint64_t)width;
    uint64_t h = (uint64_t)height;
    uint64_t d = (uint64_t)depth;
    bool shrink_height = (target != GL_TEXTURE_1D_ARRAY);
    bool shrink_depth = (target == GL_TEXTURE_3D);

    for (GLsizei lvl = 0; lvl < levels; lvl++) {
        uint64_t slice_bytes;
        if (compressed) {
            uint64_t blocks_x = (w + bw - 1ULL) / bw;
            uint64_t blocks_y = (h + bh - 1ULL) / bh;
            slice_bytes = vgpu_mul_sat(vgpu_mul_sat(blocks_x, blocks_y), block_bytes);
        } else {
            slice_bytes = vgpu_mul_sat(vgpu_mul_sat(w, h), bpp);
        }
        uint64_t lvl_bytes = vgpu_mul_sat(vgpu_mul_sat(slice_bytes, d), vgpu_mul_sat(mult, faces));
        total = vgpu_add_sat(total, lvl_bytes);
        if (w > 1) w >>= 1;
        if (shrink_height && h > 1) h >>= 1;
        if (shrink_depth && d > 1) d >>= 1;
    }
    return total;
}

static uint32_t gl_tex_sub_key(GLenum target, GLint level) {
    uint32_t face = 0;
    if (target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z) {
        face = (uint32_t)(target - GL_TEXTURE_CUBE_MAP_POSITIVE_X) + 1U;
    }
    uint32_t lvl = (level >= 0 && level < 255) ? (uint32_t)level : 0U;
    return (face << 8) | lvl;
}

static void gl_throttle_submit(uint64_t work_units, uint64_t threshold, bool already_synced, uint64_t measured_ns) {
    if (!vgpu_is_enabled() || vgpu_sm_limit_percent() >= 100) {
        return;
    }
    if (already_synced) {
        vgpu_throttle_account_busy(measured_ns, VGPU_GFX_MAX_SLEEP_NS);
        return;
    }
    if (!vgpu_throttle_should_sample(work_units, threshold, threshold, VGPU_SM_SYNC_INTERVAL_NS)) {
        return;
    }
    pfn_glFinish fin = ENSURE_GL_FN(g_real_glFinish, pfn_glFinish, "glFinish");
    if (fin == NULL) {
        return;
    }
    uint64_t t0 = vgpu_monotonic_ns();
    fin();
    uint64_t t1 = vgpu_monotonic_ns();
    if (t1 > t0) {
        vgpu_throttle_account_busy(t1 - t0, VGPU_GFX_MAX_SLEEP_NS);
    }
}

/* -------------------------------------------------------------------------
 * Internal static OpenGL / GLES / EGL / GLX hook implementations
 * ------------------------------------------------------------------------- */

static EGLContext beta9_eglCreateContext(EGLDisplay dpy, EGLConfig config, EGLContext share_context, const int *attrib_list) {
    vgpu_ensure_init();
    pfn_eglCreateContext fn = ENSURE_GL_FN(g_real_eglCreateContext, pfn_eglCreateContext, "eglCreateContext");
    if (fn == NULL) return NULL;
    EGLContext ctx = fn(dpy, config, share_context, attrib_list);
    if (ctx != NULL && vgpu_is_enabled()) {
        gl_register_context(ctx, share_context);
    }
    return ctx;
}

static EGLBoolean beta9_eglDestroyContext(EGLDisplay dpy, EGLContext ctx) {
    vgpu_ensure_init();
    pfn_eglDestroyContext fn = ENSURE_GL_FN(g_real_eglDestroyContext, pfn_eglDestroyContext, "eglDestroyContext");
    if (fn == NULL) return 0;
    uint32_t grp = 0;
    bool was_last = false;
    bool detached = (ctx != NULL && vgpu_is_enabled()) ? gl_detach_context(ctx, &grp, &was_last) : false;
    EGLBoolean ok = fn(dpy, ctx);
    if (detached) {
        if (ok) {
            if (was_last) {
                gl_release_share_group(grp);
            }
        } else {
            gl_restore_context(ctx, grp);
        }
    }
    return ok;
}

static GLXContext beta9_glXCreateContext(void *dpy, void *vis, GLXContext shareList, int direct) {
    vgpu_ensure_init();
    pfn_glXCreateContext fn = ENSURE_GL_FN(g_real_glXCreateContext, pfn_glXCreateContext, "glXCreateContext");
    if (fn == NULL) return NULL;
    GLXContext ctx = fn(dpy, vis, shareList, direct);
    if (ctx != NULL && vgpu_is_enabled()) {
        gl_register_context(ctx, shareList);
    }
    return ctx;
}

static GLXContext beta9_glXCreateNewContext(void *dpy, GLXFBConfig config, int render_type, GLXContext share_list, int direct) {
    vgpu_ensure_init();
    pfn_glXCreateNewContext fn = ENSURE_GL_FN(g_real_glXCreateNewContext, pfn_glXCreateNewContext, "glXCreateNewContext");
    if (fn == NULL) return NULL;
    GLXContext ctx = fn(dpy, config, render_type, share_list, direct);
    if (ctx != NULL && vgpu_is_enabled()) {
        gl_register_context(ctx, share_list);
    }
    return ctx;
}

static GLXContext beta9_glXCreateContextAttribsARB(void *dpy, GLXFBConfig config, GLXContext share_context, int direct, const int *attrib_list) {
    vgpu_ensure_init();
    pfn_glXCreateContextAttribsARB fn = ENSURE_GL_FN(g_real_glXCreateContextAttribsARB, pfn_glXCreateContextAttribsARB, "glXCreateContextAttribsARB");
    if (fn == NULL) return NULL;
    GLXContext ctx = fn(dpy, config, share_context, direct, attrib_list);
    if (ctx != NULL && vgpu_is_enabled()) {
        gl_register_context(ctx, share_context);
    }
    return ctx;
}

static void beta9_glXDestroyContext(void *dpy, GLXContext ctx) {
    vgpu_ensure_init();
    pfn_glXDestroyContext fn = ENSURE_GL_FN(g_real_glXDestroyContext, pfn_glXDestroyContext, "glXDestroyContext");
    if (fn == NULL) return;
    if (ctx != NULL && vgpu_is_enabled()) {
        gl_unregister_context(ctx);
    }
    fn(dpy, ctx);
}

static GLenum beta9_glGetError(void) {
    vgpu_ensure_init();
    if (t_gl_oom_error) {
        t_gl_oom_error = false;
        return GL_OUT_OF_MEMORY;
    }
    pfn_glGetError fn = ENSURE_GL_FN(g_real_glGetError, pfn_glGetError, "glGetError");
    if (fn == NULL) {
        return GL_NO_ERROR;
    }
    return fn();
}

static void override_nvx_mem_query(GLenum pname, int64_t *val) {
    if (!vgpu_is_enabled() || val == NULL) {
        return;
    }
    if (pname == GL_GPU_MEMORY_INFO_DEDICATED_VIDMEM_NVX ||
        pname == GL_GPU_MEMORY_INFO_TOTAL_AVAILABLE_MEMORY_NVX) {
        uint64_t real_bytes = (*val > 0) ? ((uint64_t)(*val) * 1024ULL) : 0ULL;
        uint64_t limit = vgpu_effective_memory_limit(real_bytes);
        if (limit > 0) {
            *val = (int64_t)(limit / 1024ULL);
        }
    } else if (pname == GL_GPU_MEMORY_INFO_CURRENT_AVAILABLE_VIDMEM_NVX) {
        uint64_t real_free_bytes = (*val > 0) ? ((uint64_t)(*val) * 1024ULL) : 0ULL;
        uint64_t limit = vgpu_effective_memory_limit(0);
        if (limit > 0) {
            uint64_t used = vgpu_current_used_bytes();
            uint64_t vfree = (limit > used) ? (limit - used) : 0ULL;
            if (real_free_bytes > 0 && vfree > real_free_bytes) {
                vfree = real_free_bytes;
            }
            *val = (int64_t)(vfree / 1024ULL);
        }
    } else if (pname == GL_GPU_MEMORY_INFO_EVICTED_MEMORY_NVX) {
        *val = 0;
    }
}

static void beta9_glGetIntegerv(GLenum pname, GLint *data) {
    vgpu_ensure_init();
    pfn_glGetIntegerv fn = ENSURE_GL_FN(g_real_glGetIntegerv, pfn_glGetIntegerv, "glGetIntegerv");
    if (fn == NULL) {
        return;
    }
    fn(pname, data);
    if (data != NULL && vgpu_is_enabled() &&
        (pname == GL_GPU_MEMORY_INFO_DEDICATED_VIDMEM_NVX ||
         pname == GL_GPU_MEMORY_INFO_TOTAL_AVAILABLE_MEMORY_NVX ||
         pname == GL_GPU_MEMORY_INFO_CURRENT_AVAILABLE_VIDMEM_NVX ||
         pname == GL_GPU_MEMORY_INFO_EVICTED_MEMORY_NVX)) {
        int64_t v = (int64_t)(*data);
        override_nvx_mem_query(pname, &v);
        *data = (GLint)v;
    }
}

static void beta9_glGetInteger64v(GLenum pname, GLint64 *data) {
    vgpu_ensure_init();
    pfn_glGetInteger64v fn = ENSURE_GL_FN(g_real_glGetInteger64v, pfn_glGetInteger64v, "glGetInteger64v");
    if (fn == NULL) {
        return;
    }
    fn(pname, data);
    if (data != NULL && vgpu_is_enabled() &&
        (pname == GL_GPU_MEMORY_INFO_DEDICATED_VIDMEM_NVX ||
         pname == GL_GPU_MEMORY_INFO_TOTAL_AVAILABLE_MEMORY_NVX ||
         pname == GL_GPU_MEMORY_INFO_CURRENT_AVAILABLE_VIDMEM_NVX ||
         pname == GL_GPU_MEMORY_INFO_EVICTED_MEMORY_NVX)) {
        int64_t v = (int64_t)(*data);
        override_nvx_mem_query(pname, &v);
        *data = (GLint64)v;
    }
}

/* Buffer allocations */

static bool gl_is_valid_buffer_usage(GLenum usage) {
    switch (usage) {
    case GL_STREAM_DRAW:
    case GL_STREAM_READ:
    case GL_STREAM_COPY:
    case GL_STATIC_DRAW:
    case GL_STATIC_READ:
    case GL_STATIC_COPY:
    case GL_DYNAMIC_DRAW:
    case GL_DYNAMIC_READ:
    case GL_DYNAMIC_COPY:
        return true;
    default:
        return false;
    }
}

/*
 * Parse the current OpenGL / OpenGL ES context version from glGetString(GL_VERSION)
 * so version-gated queries (glGetBufferParameteri64v, glGetTexLevelParameteriv)
 * are never invoked on older contexts where they would poison glGetError().
 */
static bool gl_parse_context_version(bool *is_gles_out, int *major_out, int *minor_out) {
    pfn_glGetString fn = ENSURE_GL_FN(g_real_glGetString, pfn_glGetString, "glGetString");
    if (fn == NULL) return false;
    const char *ver = (const char *)fn(GL_VERSION);
    if (ver == NULL) return false;
    bool is_gles = false;
    const char *p = ver;
    if (strncmp(p, "OpenGL ES-CM ", 13) == 0 || strncmp(p, "OpenGL ES-CL ", 13) == 0) {
        is_gles = true;
        p += 13;
    } else if (strncmp(p, "OpenGL ES ", 10) == 0) {
        is_gles = true;
        p += 10;
    }
    int major = 0, minor = 0;
    if (p[0] < '0' || p[0] > '9') return false;
    while (*p >= '0' && *p <= '9') {
        major = major * 10 + (*p - '0');
        p++;
    }
    if (*p == '.') {
        p++;
        while (*p >= '0' && *p <= '9') {
            minor = minor * 10 + (*p - '0');
            p++;
        }
    }
    *is_gles_out = is_gles;
    *major_out = major;
    *minor_out = minor;
    return true;
}

/* glGetBufferParameteri64v is core in Desktop GL >= 3.2 and GLES >= 3.0. */
static bool gl_can_query_buffer_i64v(void) {
    bool is_gles = false;
    int major = 0, minor = 0;
    if (!gl_parse_context_version(&is_gles, &major, &minor)) return false;
    if (is_gles) return major >= 3;
    return (major > 3) || (major == 3 && minor >= 2);
}

/* glGetNamedBufferParameteri64v is core in Desktop GL >= 4.5 / ARB_direct_state_access. */
static bool gl_can_query_named_buffer_i64v(void) {
    bool is_gles = false;
    int major = 0, minor = 0;
    if (!gl_parse_context_version(&is_gles, &major, &minor)) return false;
    return !is_gles && ((major > 4) || (major == 4 && minor >= 5));
}

static bool gl_query_buffer_size(GLenum target, uint64_t expected_size, uint64_t *size_out) {
    if (gl_can_query_buffer_i64v()) {
        pfn_glGetBufferParameteri64v fn64 = ENSURE_GL_FN(g_real_glGetBufferParameteri64v, pfn_glGetBufferParameteri64v, "glGetBufferParameteri64v");
        if (fn64 != NULL) {
            GLint64 sz = -1;
            fn64(target, GL_BUFFER_SIZE, &sz);
            if (sz >= 0) { *size_out = (uint64_t)sz; return true; }
        }
    }
    pfn_glGetBufferParameteriv fn32 = ENSURE_GL_FN(g_real_glGetBufferParameteriv, pfn_glGetBufferParameteriv, "glGetBufferParameteriv");
    if (fn32 != NULL) {
        GLint sz = -1;
        fn32(target, GL_BUFFER_SIZE, &sz);
        if (sz >= 0) {
            if (sz == INT32_MAX && expected_size > (uint64_t)INT32_MAX) {
                *size_out = expected_size;
            } else {
                *size_out = (uint64_t)sz;
            }
            return true;
        }
    }
    return false;
}

static bool gl_query_named_buffer_size(GLuint buffer, bool ext_dsa, uint64_t expected_size, uint64_t *size_out) {
    if (!ext_dsa || gl_can_query_named_buffer_i64v()) {
        pfn_glGetNamedBufferParameteri64v fn64 = ENSURE_GL_FN(g_real_glGetNamedBufferParameteri64v, pfn_glGetNamedBufferParameteri64v, "glGetNamedBufferParameteri64v");
        if (fn64 != NULL) {
            GLint64 sz = -1;
            fn64(buffer, GL_BUFFER_SIZE, &sz);
            if (sz >= 0) { *size_out = (uint64_t)sz; return true; }
        }
    }
    pfn_glGetNamedBufferParameteriv fn32 = ext_dsa
        ? ENSURE_GL_FN(g_real_glGetNamedBufferParameterivEXT, pfn_glGetNamedBufferParameteriv, "glGetNamedBufferParameterivEXT")
        : ENSURE_GL_FN(g_real_glGetNamedBufferParameteriv, pfn_glGetNamedBufferParameteriv, "glGetNamedBufferParameteriv");
    if (fn32 != NULL) {
        GLint sz = -1;
        fn32(buffer, GL_BUFFER_SIZE, &sz);
        if (sz >= 0) {
            /* 32-bit query saturates at INT32_MAX for valid >2 GiB buffers */
            if (sz == INT32_MAX && expected_size > (uint64_t)INT32_MAX) {
                *size_out = expected_size;
            } else {
                *size_out = (uint64_t)sz;
            }
            return true;
        }
    }
    return false;
}

static bool gl_query_buffer_immutable(GLenum target) {
    pfn_glGetBufferParameteriv fn = ENSURE_GL_FN(g_real_glGetBufferParameteriv, pfn_glGetBufferParameteriv, "glGetBufferParameteriv");
    if (fn == NULL) return false;
    GLint imm = 0;
    fn(target, GL_BUFFER_IMMUTABLE_STORAGE, &imm);
    return imm != 0;
}

static bool gl_query_named_buffer_immutable(GLuint buffer, bool ext_dsa) {
    pfn_glGetNamedBufferParameteriv fn = ext_dsa
        ? ENSURE_GL_FN(g_real_glGetNamedBufferParameterivEXT, pfn_glGetNamedBufferParameteriv, "glGetNamedBufferParameterivEXT")
        : ENSURE_GL_FN(g_real_glGetNamedBufferParameteriv, pfn_glGetNamedBufferParameteriv, "glGetNamedBufferParameteriv");
    if (fn == NULL) return false;
    GLint imm = 0;
    fn(buffer, GL_BUFFER_IMMUTABLE_STORAGE, &imm);
    return imm != 0;
}

static bool gl_query_tex_immutable(GLenum target) {
    pfn_glGetTexParameteriv fn = ENSURE_GL_FN(g_real_glGetTexParameteriv, pfn_glGetTexParameteriv, "glGetTexParameteriv");
    if (fn == NULL) return false;
    if (target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z) {
        target = GL_TEXTURE_CUBE_MAP;
    }
    GLint imm = 0;
    fn(target, GL_TEXTURE_IMMUTABLE_FORMAT, &imm);
    return imm != 0;
}

static bool gl_query_dsa_tex_immutable(GLuint texture) {
    pfn_glGetTextureParameteriv fn = ENSURE_GL_FN(g_real_glGetTextureParameteriv, pfn_glGetTextureParameteriv, "glGetTextureParameteriv");
    if (fn == NULL) return false;
    GLint imm = 0;
    fn(texture, GL_TEXTURE_IMMUTABLE_FORMAT, &imm);
    return imm != 0;
}

/*
 * Check whether glGetTexLevelParameteriv is core in the current context
 * (Desktop GL or GLES >= 3.1). On GLES 2.0/3.0, calling it produces
 * GL_INVALID_OPERATION even if libGLESv2 exports the symbol.
 */
static bool gl_can_query_tex_level(void) {
    bool is_gles = false;
    int major = 0, minor = 0;
    if (!gl_parse_context_version(&is_gles, &major, &minor)) return false;
    if (!is_gles) return true;
    return (major > 3) || (major == 3 && minor >= 1);
}

typedef enum {
    GL_QUERY_UNSUPPORTED = 0,
    GL_QUERY_OK = 1,
    GL_QUERY_FAILED = 2
} gl_query_status_t;

static uint64_t gl_level_actual_bytes(GLint w, GLint h, GLint d, GLint samples,
                                      GLenum actual_fmt, GLenum hint_format, GLenum hint_type) {
    if (w <= 0 || h <= 0 || d <= 0) {
        return 0;
    }
    uint64_t bw = 1, bh = 1, block_bytes = 0;
    if (gl_compressed_block_info(actual_fmt, &bw, &bh, &block_bytes)) {
        uint64_t bx = ((uint64_t)w + bw - 1ULL) / bw;
        uint64_t by = ((uint64_t)h + bh - 1ULL) / bh;
        return vgpu_mul_sat(vgpu_mul_sat(vgpu_mul_sat(bx, by), (uint64_t)d), block_bytes);
    }
    uint64_t mult = (samples > 1) ? (uint64_t)samples : 1ULL;
    uint64_t bpp = gl_bytes_per_pixel(actual_fmt, hint_format, hint_type);
    return vgpu_mul_sat(vgpu_mul_sat(vgpu_mul_sat((uint64_t)w, (uint64_t)h), (uint64_t)d),
                        vgpu_mul_sat(mult, bpp));
}

static gl_query_status_t gl_query_tex_level_info(GLenum target, GLint level,
                                                 bool query_depth, bool query_samples,
                                                 GLint *w_out, GLint *h_out,
                                                 GLint *d_out, GLint *s_out,
                                                 GLint *fmt_out) {
    if (!gl_can_query_tex_level()) {
        return GL_QUERY_UNSUPPORTED;
    }
    pfn_glGetTexLevelParameteriv fn = ENSURE_GL_FN(g_real_glGetTexLevelParameteriv, pfn_glGetTexLevelParameteriv, "glGetTexLevelParameteriv");
    if (fn == NULL) {
        return GL_QUERY_UNSUPPORTED;
    }
    GLint w = -1, h = -1, d = -1, s = -1, fmt = 0;
    fn(target, level, GL_TEXTURE_WIDTH, &w);
    fn(target, level, GL_TEXTURE_HEIGHT, &h);
    if (w < 0 || h < 0) return GL_QUERY_FAILED;
    fn(target, level, GL_TEXTURE_INTERNAL_FORMAT, &fmt);
    if (query_depth) {
        fn(target, level, GL_TEXTURE_DEPTH, &d);
        if (d < 0) return GL_QUERY_FAILED;
    }
    if (query_samples) {
        fn(target, level, GL_TEXTURE_SAMPLES, &s);
        if (s < 0) return GL_QUERY_FAILED;
    }
    *w_out = w;
    *h_out = h;
    if (d_out != NULL) *d_out = d;
    if (s_out != NULL) *s_out = s;
    if (fmt_out != NULL) *fmt_out = fmt;
    return GL_QUERY_OK;
}

static bool gl_is_valid_buffer_storage_flags(GLbitfield flags) {
    if ((flags & ~GL_BUFFER_STORAGE_VALID_FLAGS) != 0) {
        return false;
    }
    /* GL_MAP_PERSISTENT_BIT (0x40) requires MAP_READ (0x01) or MAP_WRITE (0x02) */
    if ((flags & 0x0040U) && !(flags & 0x0003U)) {
        return false;
    }
    /* GL_MAP_COHERENT_BIT (0x80) requires GL_MAP_PERSISTENT_BIT (0x40) */
    if ((flags & 0x0080U) && !(flags & 0x0040U)) {
        return false;
    }
    return true;
}

/* GL_RENDERBUFFER_SAMPLES is core in Desktop GL >= 3.0 and GLES >= 3.0. */
static bool gl_can_query_renderbuffer_samples(void) {
    bool is_gles = false;
    int major = 0, minor = 0;
    if (!gl_parse_context_version(&is_gles, &major, &minor)) return false;
    return major >= 3;
}

static bool gl_query_renderbuffer_state(GLenum target, GLuint rb, bool dsa, bool require_samples,
                                        GLint *w_out, GLint *h_out, GLint *samples_out, bool *samples_queried_out, GLint *fmt_out) {
    GLint w = -1, h = -1, s = 0, fmt = 0;
    bool q_samples = dsa || require_samples || gl_can_query_renderbuffer_samples();
    if (!dsa) {
        pfn_glGetRenderbufferParameteriv fn = ENSURE_GL_FN(g_real_glGetRenderbufferParameteriv, pfn_glGetRenderbufferParameteriv, "glGetRenderbufferParameteriv");
        if (fn == NULL) return false;
        fn(target, GL_RENDERBUFFER_WIDTH, &w);
        fn(target, GL_RENDERBUFFER_HEIGHT, &h);
        fn(target, GL_RENDERBUFFER_INTERNAL_FORMAT, &fmt);
        if (q_samples) {
            fn(target, GL_RENDERBUFFER_SAMPLES, &s);
        }
    } else {
        pfn_glGetNamedRenderbufferParameteriv fn = ENSURE_GL_FN(g_real_glGetNamedRenderbufferParameteriv, pfn_glGetNamedRenderbufferParameteriv, "glGetNamedRenderbufferParameteriv");
        if (fn == NULL) return false;
        fn(rb, GL_RENDERBUFFER_WIDTH, &w);
        fn(rb, GL_RENDERBUFFER_HEIGHT, &h);
        fn(rb, GL_RENDERBUFFER_INTERNAL_FORMAT, &fmt);
        fn(rb, GL_RENDERBUFFER_SAMPLES, &s);
    }
    if (w < 0 || h < 0) return false;
    *w_out = w;
    *h_out = h;
    if (samples_out != NULL) *samples_out = s;
    if (samples_queried_out != NULL) *samples_queried_out = q_samples;
    if (fmt_out != NULL) *fmt_out = fmt;
    return true;
}

static GLsizei gl_max_mip_levels(GLsizei w, GLsizei h, GLsizei d) {
    GLsizei m = w;
    if (h > m) m = h;
    if (d > m) m = d;
    GLsizei lvls = 1;
    while (m > 1) {
        m >>= 1;
        lvls++;
    }
    return lvls;
}

static GLsizei gl_max_mip_levels_for_target(GLenum target, GLsizei w, GLsizei h, GLsizei d) {
    switch (target) {
        case GL_TEXTURE_RECTANGLE:
            return 1;
        case GL_TEXTURE_1D_ARRAY:
            return gl_max_mip_levels(w, 1, 1);
        case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            return gl_max_mip_levels(w, h, 1);
        case GL_TEXTURE_3D:
            return gl_max_mip_levels(w, h, d);
        default:
            return gl_max_mip_levels(w, h, 1);
    }
}

static bool gl_valid_teximage3d_target(GLenum target) {
    return target == GL_TEXTURE_3D || target == GL_TEXTURE_2D_ARRAY || target == GL_TEXTURE_CUBE_MAP_ARRAY;
}

static bool gl_valid_texstorage2d_target(GLenum target) {
    return target == GL_TEXTURE_2D || target == GL_TEXTURE_RECTANGLE ||
           target == GL_TEXTURE_1D_ARRAY || target == GL_TEXTURE_CUBE_MAP;
}

static bool gl_valid_texstorage3d_target(GLenum target) {
    return target == GL_TEXTURE_3D || target == GL_TEXTURE_2D_ARRAY || target == GL_TEXTURE_CUBE_MAP_ARRAY;
}

static bool gl_is_depth_or_stencil_format(GLenum fmt) {
    switch (fmt) {
        case 0x1902: /* DEPTH_COMPONENT */ case 0x84F9: /* DEPTH_STENCIL */
        case 0x81A5: case 0x81A6: case 0x81A7: case 0x8CAC:
        case 0x88F0: case 0x8CAD:
        case 0x8D46: case 0x8D47: case 0x8D48: case 0x8D49:
            return true;
        default:
            return false;
    }
}

static bool gl_is_integer_internalformat(GLenum fmt) {
    switch (fmt) {
        case 0x8231: case 0x8232: case 0x8233: case 0x8234: case 0x8235: case 0x8236:
        case 0x8237: case 0x8238: case 0x8239: case 0x823A: case 0x823B: case 0x823C:
        case 0x8D70: case 0x8D71: case 0x8D76: case 0x8D77: case 0x8D7C: case 0x8D7D:
        case 0x8D82: case 0x8D83: case 0x8D88: case 0x8D89: case 0x8D8E: case 0x8D8F:
        case 0x906F: /* RGB10_A2UI */
            return true;
        default:
            return false;
    }
}

static bool gl_is_generic_compressed_format(GLenum fmt) {
    switch (fmt) {
        case 0x8225: /* GL_COMPRESSED_RED */
        case 0x8226: /* GL_COMPRESSED_RG */
        case 0x84ED: /* GL_COMPRESSED_RGB */
        case 0x84EE: /* GL_COMPRESSED_RGBA */
        case 0x8C48: /* GL_COMPRESSED_SRGB */
        case 0x8C49: /* GL_COMPRESSED_SRGB_ALPHA */
            return true;
        default:
            return false;
    }
}

static bool gl_valid_teximage2d_target_for_ctx(GLenum target, bool is_desktop) {
    if (target == GL_TEXTURE_2D ||
        (target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z)) {
        return true;
    }
    if (is_desktop && (target == GL_TEXTURE_RECTANGLE || target == GL_TEXTURE_1D_ARRAY)) {
        return true;
    }
    return false;
}

static bool gl_is_unsized_internalformat(GLenum fmt) {
    switch (fmt) {
        case 1: case 2: case 3: case 4:
        case 0x1902: /* GL_DEPTH_COMPONENT */
        case 0x1903: /* GL_RED */
        case 0x1906: /* GL_ALPHA */
        case 0x1907: /* GL_RGB */
        case 0x1908: /* GL_RGBA */
        case 0x1909: /* GL_LUMINANCE */
        case 0x190A: /* GL_LUMINANCE_ALPHA */
        case 0x80E1: /* GL_BGRA_EXT */
        case 0x8227: /* GL_RG */
        case 0x84F9: /* GL_DEPTH_STENCIL */
        case 0x8C40: /* GL_SRGB */
        case 0x8C42: /* GL_SRGB_ALPHA */
            return true;
        default:
            return false;
    }
}

static uint64_t gl_client_pixel_bytes(GLenum format, GLenum type, uint64_t *elem_size_out) {
    switch (type) {
        case 0x8032: case 0x8362: /* UNSIGNED_BYTE_3_3_2 / REV */
            *elem_size_out = 1; return 1;
        case 0x8363: case 0x8364: /* UNSIGNED_SHORT_5_6_5 / REV */
        case 0x8033: case 0x8365: /* UNSIGNED_SHORT_4_4_4_4 / REV */
        case 0x8034: case 0x8366: /* UNSIGNED_SHORT_5_5_5_1 / REV */
            *elem_size_out = 2; return 2;
        case 0x8035: case 0x8367: /* UNSIGNED_INT_8_8_8_8 / REV */
        case 0x8036: case 0x8368: /* UNSIGNED_INT_10_10_10_2 / REV */
        case 0x84FA:              /* UNSIGNED_INT_24_8 */
        case 0x8C3B: case 0x8C3E: /* 10F_11F_11F_REV / 5_9_9_9_REV */
            *elem_size_out = 4; return 4;
        case 0x8DAD:              /* FLOAT_32_UNSIGNED_INT_24_8_REV */
            *elem_size_out = 4; return 8;
        default:
            break;
    }
    uint64_t comps = 4;
    switch (format) {
        case 0x1903: case 0x8D94: case 0x1906: case 0x1909: case 0x1902: case 0x1901:
            comps = 1; break;
        case 0x8227: case 0x8228: case 0x190A:
            comps = 2; break;
        case 0x1907: case 0x8D98: case 0x80E0: case 0x8D9A:
            comps = 3; break;
        default:
            comps = 4; break;
    }
    uint64_t es = 1;
    switch (type) {
        case GL_BYTE: case GL_UNSIGNED_BYTE: es = 1; break;
        case GL_SHORT: case GL_UNSIGNED_SHORT: case GL_HALF_FLOAT: case 0x8D61: es = 2; break;
        case GL_INT: case GL_UNSIGNED_INT: case GL_FLOAT: es = 4; break;
        default: es = 1; break;
    }
    *elem_size_out = es;
    return comps * es;
}

static bool gl_pbo_is_mapped(void) {
    pfn_glGetBufferParameteriv fn = ENSURE_GL_FN(g_real_glGetBufferParameteriv, pfn_glGetBufferParameteriv, "glGetBufferParameteriv");
    if (fn == NULL) return false;
    GLint mapped = 0;
    fn(GL_PIXEL_UNPACK_BUFFER, 0x88BC /* GL_BUFFER_MAPPED */, &mapped);
    return mapped != 0;
}

static bool gl_gles3_pbo_upload_ok(GLsizei width, GLsizei height, GLsizei depth, bool is_3d,
                                   GLenum format, GLenum type, const void *pixels) {
    GLuint pbo = gl_bound_object(GL_PIXEL_UNPACK_BUFFER_BINDING);
    if (pbo == 0) {
        return true;
    }
    if (gl_pbo_is_mapped()) {
        return false;
    }
    uint64_t pbo_sz = 0;
    if (!gl_query_buffer_size(GL_PIXEL_UNPACK_BUFFER, 0, &pbo_sz)) {
        return false;
    }
    uint64_t offset = (uint64_t)(uintptr_t)pixels;
    uint64_t elem_size = 1;
    uint64_t bpp = gl_client_pixel_bytes(format, type, &elem_size);
    if (elem_size > 1 && (offset % elem_size) != 0) {
        return false;
    }
    if (width == 0 || height == 0 || depth == 0) {
        return offset <= pbo_sz;
    }
    pfn_glGetIntegerv geti = ENSURE_GL_FN(g_real_glGetIntegerv, pfn_glGetIntegerv, "glGetIntegerv");
    GLint alignment = 4, row_len = 0, skip_px = 0, skip_rows = 0, img_h = 0, skip_imgs = 0;
    if (geti != NULL) {
        geti(0x0CF5 /* GL_UNPACK_ALIGNMENT */, &alignment);
        geti(0x0CF2 /* GL_UNPACK_ROW_LENGTH */, &row_len);
        geti(0x0CF4 /* GL_UNPACK_SKIP_PIXELS */, &skip_px);
        geti(0x0CF3 /* GL_UNPACK_SKIP_ROWS */, &skip_rows);
        if (is_3d) {
            geti(0x806E /* GL_UNPACK_IMAGE_HEIGHT */, &img_h);
            geti(0x806D /* GL_UNPACK_SKIP_IMAGES */, &skip_imgs);
        }
    }
    if (alignment <= 0) alignment = 4;
    if (skip_px < 0) skip_px = 0;
    if (skip_rows < 0) skip_rows = 0;
    if (skip_imgs < 0) skip_imgs = 0;
    uint64_t eff_row_len = (row_len > 0) ? (uint64_t)row_len : (uint64_t)width;
    uint64_t eff_img_h = (img_h > 0) ? (uint64_t)img_h : (uint64_t)height;
    uint64_t row_bytes = vgpu_mul_sat(eff_row_len, bpp);
    uint64_t row_stride = row_bytes;
    if ((uint64_t)alignment > elem_size) {
        uint64_t a = (uint64_t)alignment;
        row_stride = vgpu_mul_sat((vgpu_add_sat(row_bytes, a - 1ULL)) / a, a);
    }
    uint64_t img_stride = vgpu_mul_sat(row_stride, eff_img_h);
    uint64_t start = vgpu_add_sat(offset,
        vgpu_add_sat(vgpu_mul_sat((uint64_t)skip_imgs, img_stride),
                     vgpu_add_sat(vgpu_mul_sat((uint64_t)skip_rows, row_stride),
                                  vgpu_mul_sat((uint64_t)skip_px, bpp))));
    uint64_t span = vgpu_add_sat(vgpu_mul_sat((uint64_t)(depth - 1), img_stride),
        vgpu_add_sat(vgpu_mul_sat((uint64_t)(height - 1), row_stride),
                     vgpu_mul_sat((uint64_t)width, bpp)));
    uint64_t end = vgpu_add_sat(start, span);
    return end <= pbo_sz;
}

static bool gl_gles3_compressed_pbo_ok(GLsizei imageSize, const void *data) {
    GLuint pbo = gl_bound_object(GL_PIXEL_UNPACK_BUFFER_BINDING);
    if (pbo == 0) {
        return true;
    }
    if (gl_pbo_is_mapped()) {
        return false;
    }
    uint64_t pbo_sz = 0;
    if (!gl_query_buffer_size(GL_PIXEL_UNPACK_BUFFER, 0, &pbo_sz)) {
        return false;
    }
    uint64_t offset = (uint64_t)(uintptr_t)data;
    return offset <= pbo_sz && (pbo_sz - offset) >= (uint64_t)imageSize;
}

static bool gl_is_desktop_only_compressed(GLenum fmt) {
    return (fmt >= 0x8DBBU && fmt <= 0x8DBEU) || /* RGTC1/2 */
           (fmt >= 0x8E8CU && fmt <= 0x8E8FU);   /* BPTC */
}

/* Exact GLES 2.0 / 3.x Table 3.2 (internalformat, format, type) validation */
static bool gl_is_valid_gles_pixel_tuple(int gles_major, int gles_minor, GLenum internalformat, GLenum format, GLenum type) {
    if (gl_is_unsized_internalformat(internalformat)) {
        if (internalformat >= 1 && internalformat <= 4) return false;
        if (internalformat == 0x80E1 /* GL_BGRA_EXT */) {
            return format == 0x80E1 && type == GL_UNSIGNED_BYTE;
        }
        if (internalformat == GL_RGBA && format == 0x80E1 /* GL_BGRA_EXT */) {
            return type == GL_UNSIGNED_BYTE;
        }
        if (internalformat != format) {
            return false;
        }
        switch (internalformat) {
            case 0x1906: /* ALPHA */ case 0x1909: /* LUMINANCE */ case 0x190A: /* LUMINANCE_ALPHA */
                return type == GL_UNSIGNED_BYTE || type == GL_FLOAT || type == 0x8D61 /* HALF_FLOAT_OES */;
            case GL_RGB:
                return type == GL_UNSIGNED_BYTE || type == 0x8363 /* UNSIGNED_SHORT_5_6_5 */ ||
                       type == GL_FLOAT || type == 0x8D61;
            case GL_RGBA:
                return type == GL_UNSIGNED_BYTE || type == 0x8033 /* UNSIGNED_SHORT_4_4_4_4 */ ||
                       type == 0x8034 /* UNSIGNED_SHORT_5_5_5_1 */ || type == GL_FLOAT || type == 0x8D61;
            case GL_DEPTH_COMPONENT:
                return type == GL_UNSIGNED_SHORT || type == GL_UNSIGNED_INT;
            case GL_DEPTH_STENCIL:
                return type == 0x84FA /* UNSIGNED_INT_24_8 */;
            default:
                return false;
        }
    }
    /* Core GLES 2.0 does not accept sized internalformats in glTexImage2D */
    if (gles_major < 3) {
        return false;
    }
    bool gles31 = (gles_major > 3) || (gles_major == 3 && gles_minor >= 1);
    bool gles32 = (gles_major > 3) || (gles_major == 3 && gles_minor >= 2);
    switch (internalformat) {
        case GL_R8:            return format == GL_RED && type == GL_UNSIGNED_BYTE;
        case 0x8F94:           return format == GL_RED && type == GL_BYTE;
        case GL_RG8:           return format == GL_RG && type == GL_UNSIGNED_BYTE;
        case 0x8F95:           return format == GL_RG && type == GL_BYTE;
        case GL_RGB8:
        case GL_SRGB8:         return format == GL_RGB && type == GL_UNSIGNED_BYTE;
        case 0x8F96:           return format == GL_RGB && type == GL_BYTE;
        case GL_RGB565:        return format == GL_RGB && (type == GL_UNSIGNED_BYTE || type == 0x8363);
        case GL_RGBA8:
        case GL_SRGB8_ALPHA8:  return format == GL_RGBA && type == GL_UNSIGNED_BYTE;
        case 0x93A1: /* BGRA8_EXT */ return format == 0x80E1 && type == GL_UNSIGNED_BYTE;
        case 0x8F97:           return format == GL_RGBA && type == GL_BYTE;
        case GL_RGBA4:         return format == GL_RGBA && (type == GL_UNSIGNED_BYTE || type == 0x8033);
        case GL_RGB5_A1:       return format == GL_RGBA && (type == GL_UNSIGNED_BYTE || type == 0x8034 || type == 0x8368);
        case GL_RGB10_A2:      return format == GL_RGBA && type == 0x8368 /* UNSIGNED_INT_2_10_10_10_REV */;
        case 0x906F:           return format == 0x8D99 /* RGBA_INTEGER */ && type == 0x8368;
        case GL_R16:           return gles31 && format == GL_RED && type == GL_UNSIGNED_SHORT;
        case GL_RG16:          return gles31 && format == GL_RG && type == GL_UNSIGNED_SHORT;
        case GL_RGB16:         return gles31 && format == GL_RGB && type == GL_UNSIGNED_SHORT;
        case GL_RGBA16:        return gles31 && format == GL_RGBA && type == GL_UNSIGNED_SHORT;
        case 0x8F98:           return gles31 && format == GL_RED && type == GL_SHORT;
        case 0x8F99:           return gles31 && format == GL_RG && type == GL_SHORT;
        case 0x8F9A:           return gles31 && format == GL_RGB && type == GL_SHORT;
        case 0x8F9B:           return gles31 && format == GL_RGBA && type == GL_SHORT;
        case GL_R16F:          return format == GL_RED && (type == GL_HALF_FLOAT || type == GL_FLOAT);
        case GL_RG16F:         return format == GL_RG && (type == GL_HALF_FLOAT || type == GL_FLOAT);
        case GL_RGB16F:        return format == GL_RGB && (type == GL_HALF_FLOAT || type == GL_FLOAT);
        case GL_RGBA16F:       return format == GL_RGBA && (type == GL_HALF_FLOAT || type == GL_FLOAT);
        case GL_R32F:          return format == GL_RED && type == GL_FLOAT;
        case GL_RG32F:         return format == GL_RG && type == GL_FLOAT;
        case GL_RGB32F:        return format == GL_RGB && type == GL_FLOAT;
        case GL_RGBA32F:       return format == GL_RGBA && type == GL_FLOAT;
        case GL_R11F_G11F_B10F:return format == GL_RGB && (type == 0x8C3B || type == GL_HALF_FLOAT || type == GL_FLOAT);
        case GL_RGB9_E5:       return format == GL_RGB && (type == 0x8C3E || type == GL_HALF_FLOAT || type == GL_FLOAT);
        case GL_R8I:           return format == 0x8D94 /* RED_INTEGER */ && type == GL_BYTE;
        case GL_R8UI:          return format == 0x8D94 && type == GL_UNSIGNED_BYTE;
        case GL_R16I:          return format == 0x8D94 && type == GL_SHORT;
        case GL_R16UI:         return format == 0x8D94 && type == GL_UNSIGNED_SHORT;
        case GL_R32I:          return format == 0x8D94 && type == GL_INT;
        case GL_R32UI:         return format == 0x8D94 && type == GL_UNSIGNED_INT;
        case GL_RG8I:          return format == 0x8228 /* RG_INTEGER */ && type == GL_BYTE;
        case GL_RG8UI:         return format == 0x8228 && type == GL_UNSIGNED_BYTE;
        case GL_RG16I:         return format == 0x8228 && type == GL_SHORT;
        case GL_RG16UI:        return format == 0x8228 && type == GL_UNSIGNED_SHORT;
        case GL_RG32I:         return format == 0x8228 && type == GL_INT;
        case GL_RG32UI:        return format == 0x8228 && type == GL_UNSIGNED_INT;
        case GL_RGB8I:         return format == 0x8D98 /* RGB_INTEGER */ && type == GL_BYTE;
        case GL_RGB8UI:        return format == 0x8D98 && type == GL_UNSIGNED_BYTE;
        case GL_RGB16I:        return format == 0x8D98 && type == GL_SHORT;
        case GL_RGB16UI:       return format == 0x8D98 && type == GL_UNSIGNED_SHORT;
        case GL_RGB32I:        return format == 0x8D98 && type == GL_INT;
        case GL_RGB32UI:       return format == 0x8D98 && type == GL_UNSIGNED_INT;
        case GL_RGBA8I:        return format == 0x8D99 /* RGBA_INTEGER */ && type == GL_BYTE;
        case GL_RGBA8UI:       return format == 0x8D99 && type == GL_UNSIGNED_BYTE;
        case GL_RGBA16I:       return format == 0x8D99 && type == GL_SHORT;
        case GL_RGBA16UI:      return format == 0x8D99 && type == GL_UNSIGNED_SHORT;
        case GL_RGBA32I:       return format == 0x8D99 && type == GL_INT;
        case GL_RGBA32UI:      return format == 0x8D99 && type == GL_UNSIGNED_INT;
        case GL_DEPTH_COMPONENT16:  return format == GL_DEPTH_COMPONENT && (type == GL_UNSIGNED_SHORT || type == GL_UNSIGNED_INT);
        case GL_DEPTH_COMPONENT24:  return format == GL_DEPTH_COMPONENT && type == GL_UNSIGNED_INT;
        case GL_DEPTH_COMPONENT32F: return format == GL_DEPTH_COMPONENT && type == GL_FLOAT;
        case GL_DEPTH24_STENCIL8:   return format == GL_DEPTH_STENCIL && type == 0x84FA;
        case GL_DEPTH32F_STENCIL8:  return format == GL_DEPTH_STENCIL && type == 0x8DAD;
        case 0x8D48: /* GL_STENCIL_INDEX8 */
            return gles32 && format == 0x1901 /* GL_STENCIL_INDEX */ && type == GL_UNSIGNED_BYTE;
        default:
            return false;
    }
}

static bool gl_is_valid_internalformat(GLenum internalformat, bool require_sized);

static bool gl_is_valid_gles_copy_tex_format(int gles_major, GLenum internalformat) {
    if (gles_major < 3) {
        switch (internalformat) {
            case 0x1906: /* ALPHA */ case 0x1909: /* LUMINANCE */ case 0x190A: /* LUMINANCE_ALPHA */
            case GL_RGB: case GL_RGBA: case 0x80E1: /* GL_BGRA_EXT */
                return true;
            default:
                return false;
        }
    }
    /* GLES 3.0+ supports unsized color, normalized, integer, and EXT_color_buffer_float formats */
    uint64_t bw = 0, bh = 0, bb = 0;
    if (!gl_is_valid_internalformat(internalformat, false) ||
        gl_compressed_block_info(internalformat, &bw, &bh, &bb) ||
        gl_is_generic_compressed_format(internalformat) ||
        gl_is_depth_or_stencil_format(internalformat) ||
        (internalformat >= 1 && internalformat <= 4)) {
        return false;
    }
    return true;
}

static bool gl_is_valid_pixel_format_type(GLenum internalformat, GLenum format, GLenum type,
                                          bool is_desktop, int gl_major, int gl_minor, bool allow_compressed) {
    uint64_t bw = 0, bh = 0, bb = 0;
    bool is_compressed = gl_compressed_block_info(internalformat, &bw, &bh, &bb) ||
                         gl_is_generic_compressed_format(internalformat);
    if (is_compressed && !allow_compressed) {
        return false;
    }
    if (!is_desktop) {
        return gl_is_valid_gles_pixel_tuple(gl_major, gl_minor, internalformat, format, type);
    }
    bool fmt_ok = false;
    bool fmt_depth = false;
    bool fmt_int = false;
    switch (format) {
        case 0x1903: /* RED */ case 0x1906: /* ALPHA */ case 0x1907: /* RGB */ case 0x1908: /* RGBA */
        case 0x1909: /* LUMINANCE */ case 0x190A: /* LUMINANCE_ALPHA */
        case 0x80E0: /* BGR */ case 0x80E1: /* BGRA */
        case 0x8227: /* RG */
            fmt_ok = true;
            break;
        case 0x8D94: /* RED_INTEGER */ case 0x8228: /* RG_INTEGER */
        case 0x8D98: /* RGB_INTEGER */ case 0x8D99: /* RGBA_INTEGER */
        case 0x8D9A: /* BGR_INTEGER */ case 0x8D9B: /* BGRA_INTEGER */
            fmt_ok = true;
            fmt_int = true;
            break;
        case 0x1902: /* DEPTH_COMPONENT */ case 0x84F9: /* DEPTH_STENCIL */ case 0x1901: /* STENCIL_INDEX */
            fmt_ok = true;
            fmt_depth = true;
            break;
        default:
            break;
    }
    if (!fmt_ok) return false;
    if (is_compressed && (fmt_depth || fmt_int)) {
        return false;
    }
    if (!is_compressed && gl_is_depth_or_stencil_format(internalformat) != fmt_depth) {
        return false;
    }
    if (!is_compressed && !fmt_depth && gl_is_integer_internalformat(internalformat) != fmt_int) {
        return false;
    }
    if (format == 0x84F9 /* GL_DEPTH_STENCIL */) {
        return type == 0x84FA /* UNSIGNED_INT_24_8 */ || type == 0x8DAD /* FLOAT_32_UNSIGNED_INT_24_8_REV */;
    }
    switch (type) {
        case 0x1400: /* BYTE */ case 0x1401: /* UNSIGNED_BYTE */
        case 0x1402: /* SHORT */ case 0x1403: /* UNSIGNED_SHORT */
        case 0x1404: /* INT */ case 0x1405: /* UNSIGNED_INT */
            return true;
        case 0x1406: /* FLOAT */ case 0x140B: /* HALF_FLOAT */ case 0x8D61: /* HALF_FLOAT_OES */
            return !fmt_int;
        case 0x8032: /* UNSIGNED_BYTE_3_3_2 */ case 0x8362: /* UNSIGNED_BYTE_2_3_3_REV */
        case 0x8363: /* UNSIGNED_SHORT_5_6_5 */ case 0x8364: /* UNSIGNED_SHORT_5_6_5_REV */
        case 0x8C3B: /* UNSIGNED_INT_10F_11F_11F_REV */ case 0x8C3E: /* UNSIGNED_INT_5_9_9_9_REV */
            return format == 0x1907 /* GL_RGB */;
        case 0x8033: /* UNSIGNED_SHORT_4_4_4_4 */ case 0x8365: /* UNSIGNED_SHORT_4_4_4_4_REV */
        case 0x8034: /* UNSIGNED_SHORT_5_5_5_1 */ case 0x8366: /* UNSIGNED_SHORT_1_5_5_5_REV */
        case 0x8035: /* UNSIGNED_INT_8_8_8_8 */ case 0x8367: /* UNSIGNED_INT_8_8_8_8_REV */
        case 0x8036: /* UNSIGNED_INT_10_10_10_2 */ case 0x8368: /* UNSIGNED_INT_2_10_10_10_REV */
            return format == 0x1908 /* GL_RGBA */ || format == 0x80E1 /* GL_BGRA */ ||
                   format == 0x8D99 /* GL_RGBA_INTEGER */ || format == 0x8D9B /* GL_BGRA_INTEGER */;
        case 0x84FA: /* UNSIGNED_INT_24_8 */ case 0x8DAD: /* FLOAT_32_UNSIGNED_INT_24_8_REV */
            return false; /* handled above for GL_DEPTH_STENCIL */
        default:
            return false;
    }
}

static bool gl_is_valid_internalformat(GLenum internalformat, bool require_sized);

static bool gl_is_valid_renderbuffer_format(GLenum internalformat) {
    uint64_t bw = 0, bh = 0, bb = 0;
    if (gl_compressed_block_info(internalformat, &bw, &bh, &bb) ||
        gl_is_generic_compressed_format(internalformat)) {
        return false;
    }
    /* SNORM and RGB9_E5 formats are not color-renderable in OpenGL / GLES */
    if ((internalformat >= 0x8F94 && internalformat <= 0x8F9B) || internalformat == 0x8C3D) {
        return false;
    }
    return gl_is_valid_internalformat(internalformat, false);
}

/*
 * Check whether internalformat is a valid sized (or unsized if !require_sized)
 * OpenGL / GLES internal format so invalid enum probes (e.g. 0xDEADBEEF or
 * unsized GL_RGBA passed to glTexStorage2D) cannot reset tracked VRAM.
 */
static bool gl_is_valid_internalformat(GLenum internalformat, bool require_sized) {
    uint64_t bw = 0, bh = 0, bb = 0;
    if (gl_compressed_block_info(internalformat, &bw, &bh, &bb)) {
        return true;
    }
    switch (internalformat) {
        /* Unsized base internal formats (only valid for glTexImage*, NOT glTexStorage*) */
        case 1: case 2: case 3: case 4:
        case 0x1902: /* GL_DEPTH_COMPONENT */
        case 0x1903: /* GL_RED */
        case 0x1906: /* GL_ALPHA */
        case 0x1907: /* GL_RGB */
        case 0x1908: /* GL_RGBA */
        case 0x1909: /* GL_LUMINANCE */
        case 0x190A: /* GL_LUMINANCE_ALPHA */
        case 0x80E1: /* GL_BGRA_EXT */
        case 0x8227: /* GL_RG */
        case 0x84F9: /* GL_DEPTH_STENCIL */
        case 0x8C40: /* GL_SRGB */
        case 0x8C42: /* GL_SRGB_ALPHA */
        case 0x8225: /* GL_COMPRESSED_RED */
        case 0x8226: /* GL_COMPRESSED_RG */
        case 0x84ED: /* GL_COMPRESSED_RGB */
        case 0x84EE: /* GL_COMPRESSED_RGBA */
        case 0x8C48: /* GL_COMPRESSED_SRGB */
        case 0x8C49: /* GL_COMPRESSED_SRGB_ALPHA */
            return !require_sized;
        /* Sized color, float, integer, sRGB, depth & stencil formats */
        case 0x2A10: /* R3_G3_B2 */ case 0x804F: /* RGB4 */ case 0x8050: /* RGB5 */
        case 0x8051: /* RGB8 */ case 0x8052: /* RGB10 */ case 0x8053: /* RGB12 */
        case 0x8055: /* RGBA2 */ case 0x8058: /* RGBA8 */ case 0x8059: /* RGB10_A2 */
        case 0x805A: /* RGBA12 */ case 0x93A1: /* BGRA8_EXT */
        case 0x8056: /* RGBA4 */ case 0x8057: /* RGB5_A1 */ case 0x8D62: /* RGB565 */
        case 0x805B: /* RGBA16 */ case 0x8054: /* RGB16 */
        case 0x8229: /* R8 */ case 0x822A: /* R16 */ case 0x822B: /* RG8 */ case 0x822C: /* RG16 */
        case 0x822D: /* R16F */ case 0x822E: /* R32F */ case 0x822F: /* RG16F */ case 0x8230: /* RG32F */
        case 0x8231: /* R8I */ case 0x8232: /* R8UI */ case 0x8233: /* R16I */ case 0x8234: /* R16UI */
        case 0x8235: /* R32I */ case 0x8236: /* R32UI */
        case 0x8237: /* RG8I */ case 0x8238: /* RG8UI */ case 0x8239: /* RG16I */ case 0x823A: /* RG16UI */
        case 0x823B: /* RG32I */ case 0x823C: /* RG32UI */
        case 0x8814: /* RGBA32F */ case 0x8815: /* RGB32F */
        case 0x881A: /* RGBA16F */ case 0x881B: /* RGB16F */
        case 0x8C3A: /* R11F_G11F_B10F */ case 0x8C3D: /* RGB9_E5 */
        case 0x8C41: /* SRGB8 */ case 0x8C43: /* SRGB8_ALPHA8 */
        case 0x8D70: /* RGBA32UI */ case 0x8D71: /* RGB32UI */
        case 0x8D76: /* RGBA16UI */ case 0x8D77: /* RGB16UI */
        case 0x8D7C: /* RGBA8UI */ case 0x8D7D: /* RGB8UI */
        case 0x8D82: /* RGBA32I */ case 0x8D83: /* RGB32I */
        case 0x8D88: /* RGBA16I */ case 0x8D89: /* RGB16I */
        case 0x8D8E: /* RGBA8I */ case 0x8D8F: /* RGB8I */
        case 0x8F94: /* R8_SNORM */ case 0x8F95: /* RG8_SNORM */ case 0x8F96: /* RGB8_SNORM */ case 0x8F97: /* RGBA8_SNORM */
        case 0x8F98: /* R16_SNORM */ case 0x8F99: /* RG16_SNORM */ case 0x8F9A: /* RGB16_SNORM */ case 0x8F9B: /* RGBA16_SNORM */
        case 0x906F: /* RGB10_A2UI */
        case 0x81A5: /* DEPTH_COMPONENT16 */ case 0x81A6: /* DEPTH_COMPONENT24 */ case 0x81A7: /* DEPTH_COMPONENT32 */
        case 0x8CAC: /* DEPTH_COMPONENT32F */
        case 0x88F0: /* DEPTH24_STENCIL8 */ case 0x8CAD: /* DEPTH32F_STENCIL8 */
        case 0x8D46: /* STENCIL_INDEX1 */ case 0x8D47: /* STENCIL_INDEX4 */ case 0x8D48: /* STENCIL_INDEX8 */ case 0x8D49: /* STENCIL_INDEX16 */
            return true;
        default:
            return false;
    }
}

static void beta9_glBufferData(GLenum target, GLsizeiptr size, const void *data, GLenum usage) {
    vgpu_ensure_init();
    pfn_glBufferData fn = ENSURE_GL_FN(g_real_glBufferData, pfn_glBufferData, "glBufferData");
    if (fn == NULL) return;
    GLuint buf = 0;
    uint32_t grp = 0;
    uint64_t prev_bytes = 0;
    bool track = false;
    if (vgpu_is_enabled() && size >= 0 && gl_is_valid_buffer_usage(usage)) {
        buf = gl_bound_object(buffer_binding_for_target(target));
        if (buf != 0) {
            grp = gl_current_share_group();
            uint64_t key = gl_buf_key(grp, buf);
            if (!gl_imm_has(g_gl_imm_bufs, key)) {
                /* Reserve growth before driver call; defer shrinks until GL confirms new size */
                if (!vgpu_update_allocation_grow_only(key, grp, (uint64_t)size, VGPU_KIND_GL_BUFFER, &prev_bytes)) {
                    t_gl_oom_error = true;
                    return;
                }
                track = true;
            }
        }
    }
    fn(target, size, data, usage);
    if (track) {
        uint64_t key = gl_buf_key(grp, buf);
        uint64_t actual = 0;
        if (gl_query_buffer_size(target, (uint64_t)size, &actual)) {
            vgpu_force_update_allocation(key, grp, actual, VGPU_KIND_GL_BUFFER);
        } else {
            vgpu_force_update_allocation(key, grp, prev_bytes, VGPU_KIND_GL_BUFFER);
        }
    }
}

static void beta9_glNamedBufferData(GLuint buffer, GLsizeiptr size, const void *data, GLenum usage) {
    vgpu_ensure_init();
    pfn_glNamedBufferData fn = ENSURE_GL_FN(g_real_glNamedBufferData, pfn_glNamedBufferData, "glNamedBufferData");
    if (fn == NULL) return;
    uint32_t grp = 0;
    uint64_t prev_bytes = 0;
    bool track = false;
    if (vgpu_is_enabled() && buffer != 0 && size >= 0 && gl_is_valid_buffer_usage(usage)) {
        grp = gl_current_share_group();
        uint64_t key = gl_buf_key(grp, buffer);
        if (!gl_imm_has(g_gl_imm_bufs, key)) {
            if (!vgpu_update_allocation_grow_only(key, grp, (uint64_t)size, VGPU_KIND_GL_BUFFER, &prev_bytes)) {
                t_gl_oom_error = true;
                return;
            }
            track = true;
        }
    }
    fn(buffer, size, data, usage);
    if (track) {
        uint64_t key = gl_buf_key(grp, buffer);
        uint64_t actual = 0;
        if (gl_query_named_buffer_size(buffer, false, (uint64_t)size, &actual)) {
            vgpu_force_update_allocation(key, grp, actual, VGPU_KIND_GL_BUFFER);
        } else {
            vgpu_force_update_allocation(key, grp, prev_bytes, VGPU_KIND_GL_BUFFER);
        }
    }
}

static void beta9_glNamedBufferDataEXT(GLuint buffer, GLsizeiptr size, const void *data, GLenum usage) {
    vgpu_ensure_init();
    pfn_glNamedBufferData fn = ENSURE_GL_FN(g_real_glNamedBufferDataEXT, pfn_glNamedBufferData, "glNamedBufferDataEXT");
    if (fn == NULL) return;
    uint32_t grp = 0;
    uint64_t prev_bytes = 0;
    bool track = false;
    if (vgpu_is_enabled() && buffer != 0 && size >= 0 && gl_is_valid_buffer_usage(usage)) {
        grp = gl_current_share_group();
        uint64_t key = gl_buf_key(grp, buffer);
        if (!gl_imm_has(g_gl_imm_bufs, key)) {
            if (!vgpu_update_allocation_grow_only(key, grp, (uint64_t)size, VGPU_KIND_GL_BUFFER, &prev_bytes)) {
                t_gl_oom_error = true;
                return;
            }
            track = true;
        }
    }
    fn(buffer, size, data, usage);
    if (track) {
        uint64_t key = gl_buf_key(grp, buffer);
        uint64_t actual = 0;
        if (gl_query_named_buffer_size(buffer, true, (uint64_t)size, &actual)) {
            vgpu_force_update_allocation(key, grp, actual, VGPU_KIND_GL_BUFFER);
        } else {
            vgpu_force_update_allocation(key, grp, prev_bytes, VGPU_KIND_GL_BUFFER);
        }
    }
}

static void beta9_glBufferStorage_common(pfn_glBufferStorage fn, GLenum target, GLsizeiptr size, const void *data, GLbitfield flags) {
    if (fn == NULL) return;
    GLuint buf = 0;
    uint32_t grp = 0;
    uint64_t prev_bytes = 0;
    bool track = false;
    if (vgpu_is_enabled() && size > 0 && gl_is_valid_buffer_storage_flags(flags)) {
        buf = gl_bound_object(buffer_binding_for_target(target));
        if (buf != 0) {
            grp = gl_current_share_group();
            uint64_t key = gl_buf_key(grp, buf);
            if (!gl_imm_has(g_gl_imm_bufs, key)) {
                if (!vgpu_update_allocation_grow_only(key, grp, (uint64_t)size, VGPU_KIND_GL_BUFFER, &prev_bytes)) {
                    t_gl_oom_error = true;
                    return;
                }
                track = true;
            }
        }
    }
    fn(target, size, data, flags);
    if (track) {
        uint64_t key = gl_buf_key(grp, buf);
        uint64_t actual = 0;
        /* GL_BUFFER_IMMUTABLE_STORAGE is core to glBufferStorage*; verify driver accepted it */
        if (gl_query_buffer_immutable(target) && gl_query_buffer_size(target, (uint64_t)size, &actual) && actual == (uint64_t)size) {
            vgpu_force_update_allocation(key, grp, actual, VGPU_KIND_GL_BUFFER);
            gl_imm_mark(g_gl_imm_bufs, &g_gl_imm_buf_count, key);
        } else {
            vgpu_force_update_allocation(key, grp, prev_bytes, VGPU_KIND_GL_BUFFER);
        }
    }
}

static void beta9_glBufferStorage(GLenum target, GLsizeiptr size, const void *data, GLbitfield flags) {
    vgpu_ensure_init();
    beta9_glBufferStorage_common(ENSURE_GL_FN(g_real_glBufferStorage, pfn_glBufferStorage, "glBufferStorage"), target, size, data, flags);
}

static void beta9_glBufferStorageEXT(GLenum target, GLsizeiptr size, const void *data, GLbitfield flags) {
    vgpu_ensure_init();
    beta9_glBufferStorage_common(ENSURE_GL_FN(g_real_glBufferStorageEXT, pfn_glBufferStorage, "glBufferStorageEXT"), target, size, data, flags);
}

static void beta9_glNamedBufferStorage(GLuint buffer, GLsizeiptr size, const void *data, GLbitfield flags) {
    vgpu_ensure_init();
    pfn_glNamedBufferStorage fn = ENSURE_GL_FN(g_real_glNamedBufferStorage, pfn_glNamedBufferStorage, "glNamedBufferStorage");
    if (fn == NULL) return;
    uint32_t grp = 0;
    uint64_t prev_bytes = 0;
    bool track = false;
    if (vgpu_is_enabled() && buffer != 0 && size > 0 && gl_is_valid_buffer_storage_flags(flags)) {
        grp = gl_current_share_group();
        uint64_t key = gl_buf_key(grp, buffer);
        if (!gl_imm_has(g_gl_imm_bufs, key)) {
            if (!vgpu_update_allocation_grow_only(key, grp, (uint64_t)size, VGPU_KIND_GL_BUFFER, &prev_bytes)) {
                t_gl_oom_error = true;
                return;
            }
            track = true;
        }
    }
    fn(buffer, size, data, flags);
    if (track) {
        uint64_t key = gl_buf_key(grp, buffer);
        uint64_t actual = 0;
        if (gl_query_named_buffer_immutable(buffer, false) && gl_query_named_buffer_size(buffer, false, (uint64_t)size, &actual) && actual == (uint64_t)size) {
            vgpu_force_update_allocation(key, grp, actual, VGPU_KIND_GL_BUFFER);
            gl_imm_mark(g_gl_imm_bufs, &g_gl_imm_buf_count, key);
        } else {
            vgpu_force_update_allocation(key, grp, prev_bytes, VGPU_KIND_GL_BUFFER);
        }
    }
}

static void beta9_glNamedBufferStorageEXT(GLuint buffer, GLsizeiptr size, const void *data, GLbitfield flags) {
    vgpu_ensure_init();
    pfn_glNamedBufferStorage fn = ENSURE_GL_FN(g_real_glNamedBufferStorageEXT, pfn_glNamedBufferStorage, "glNamedBufferStorageEXT");
    if (fn == NULL) return;
    uint32_t grp = 0;
    uint64_t prev_bytes = 0;
    bool track = false;
    if (vgpu_is_enabled() && buffer != 0 && size > 0 && gl_is_valid_buffer_storage_flags(flags)) {
        grp = gl_current_share_group();
        uint64_t key = gl_buf_key(grp, buffer);
        if (!gl_imm_has(g_gl_imm_bufs, key)) {
            if (!vgpu_update_allocation_grow_only(key, grp, (uint64_t)size, VGPU_KIND_GL_BUFFER, &prev_bytes)) {
                t_gl_oom_error = true;
                return;
            }
            track = true;
        }
    }
    fn(buffer, size, data, flags);
    if (track) {
        uint64_t key = gl_buf_key(grp, buffer);
        uint64_t actual = 0;
        if (gl_query_named_buffer_immutable(buffer, true) && gl_query_named_buffer_size(buffer, true, (uint64_t)size, &actual) && actual == (uint64_t)size) {
            vgpu_force_update_allocation(key, grp, actual, VGPU_KIND_GL_BUFFER);
            gl_imm_mark(g_gl_imm_bufs, &g_gl_imm_buf_count, key);
        } else {
            vgpu_force_update_allocation(key, grp, prev_bytes, VGPU_KIND_GL_BUFFER);
        }
    }
}

static void beta9_glDeleteBuffers(GLsizei n, const GLuint *buffers) {
    vgpu_ensure_init();
    /* Release BEFORE driver delete to prevent multi-threaded ID-reuse race */
    if (vgpu_is_enabled() && buffers != NULL && n > 0) {
        uint32_t grp = gl_current_share_group();
        for (GLsizei i = 0; i < n; i++) {
            if (buffers[i] != 0) {
                uint64_t key = gl_buf_key(grp, buffers[i]);
                gl_imm_clear(g_gl_imm_bufs, &g_gl_imm_buf_count, key);
                (void)vgpu_release_allocation(key, 0, VGPU_KIND_GL_BUFFER);
            }
        }
    }
    pfn_glDeleteBuffers fn = ENSURE_GL_FN(g_real_glDeleteBuffers, pfn_glDeleteBuffers, "glDeleteBuffers");
    if (fn != NULL) {
        fn(n, buffers);
    }
}

/* Texture allocations */

static void gl_reconcile_tex_level(GLenum target, GLint level, GLsizei width, GLsizei height,
                                   GLsizei depth, bool check_depth,
                                   GLenum req_internalformat, GLenum req_format, GLenum req_type,
                                   uint64_t key, uint64_t owner, uint64_t new_bytes, uint64_t prev_bytes) {
    GLint aw = -1, ah = -1, ad = -1, afmt = 0;
    gl_query_status_t st = gl_query_tex_level_info(target, level, check_depth, false, &aw, &ah, &ad, NULL, &afmt);
    if (st == GL_QUERY_OK) {
        if (aw == 0 || ah == 0 || (check_depth && ad == 0)) {
            if (width == 0 || height == 0 || (check_depth && depth == 0)) {
                vgpu_force_update_allocation(key, owner, 0, VGPU_KIND_GL_TEXTURE);
            } else {
                vgpu_force_update_allocation(key, owner, prev_bytes, VGPU_KIND_GL_TEXTURE);
            }
        } else if (aw == width && ah == height && (!check_depth || ad == depth)) {
            GLenum hint_fmt = ((GLenum)afmt == req_internalformat) ? req_format : 0;
            GLenum hint_type = ((GLenum)afmt == req_internalformat) ? req_type : 0;
            uint64_t actual = (afmt > 0) ? gl_level_actual_bytes(aw, ah, check_depth ? ad : 1, 1, (GLenum)afmt, hint_fmt, hint_type) : new_bytes;
            vgpu_force_update_allocation(key, owner, actual, VGPU_KIND_GL_TEXTURE);
        } else {
            vgpu_force_update_allocation(key, owner, prev_bytes, VGPU_KIND_GL_TEXTURE);
        }
    } else if (st == GL_QUERY_FAILED) {
        /* Driver rejected the query (e.g. out-of-range level or invalid target): roll back */
        vgpu_force_update_allocation(key, owner, prev_bytes, VGPU_KIND_GL_TEXTURE);
    } else {
        /*
         * GLES 2.0/3.0 (no glGetTexLevelParameteriv): cannot verify via driver
         * whether a shrinking re-specification succeeded or failed, so stay
         * fail-closed grow-only until glDeleteTextures() / context destroy.
         */
        uint64_t keep = (new_bytes > prev_bytes) ? new_bytes : prev_bytes;
        vgpu_force_update_allocation(key, owner, keep, VGPU_KIND_GL_TEXTURE);
    }
}

static void beta9_glTexImage2D(GLenum target, GLint level, GLint internalformat, GLsizei width, GLsizei height,
                               GLint border, GLenum format, GLenum type, const void *pixels) {
    vgpu_ensure_init();
    pfn_glTexImage2D fn = ENSURE_GL_FN(g_real_glTexImage2D, pfn_glTexImage2D, "glTexImage2D");
    if (fn == NULL) return;
    uint64_t key = 0, owner = 0, bytes = 0, prev_bytes = 0;
    bool track = false;
    if (vgpu_is_enabled()) {
        bool is_gles = false;
        int gl_major = 0, gl_minor = 0;
        bool has_ver = gl_parse_context_version(&is_gles, &gl_major, &gl_minor);
        bool is_desktop = has_ver && !is_gles;
        bool allow_compressed = is_desktop && (target != GL_TEXTURE_RECTANGLE);
        if (gl_valid_teximage2d_target_for_ctx(target, is_desktop) &&
            level >= 0 && level < 255 && border == 0 && width >= 0 && height >= 0 &&
            !(target == GL_TEXTURE_RECTANGLE && level != 0) &&
            !((target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z) && width != height) &&
            gl_is_valid_internalformat((GLenum)internalformat, false) &&
            gl_is_valid_pixel_format_type((GLenum)internalformat, format, type, is_desktop, gl_major, gl_minor, allow_compressed)) {
            GLuint tex = gl_bound_object(texture_binding_for_target(target));
            if (tex != 0) {
                uint32_t grp = gl_current_share_group();
                owner = gl_tex_owner(grp, tex);
                if (!gl_imm_has(g_gl_imm_texs, owner)) {
                    bytes = gl_level_actual_bytes(width, height, 1, 1, (GLenum)internalformat, format, type);
                    bool pbo_ok = true;
                    if (is_gles && gl_major == 3 && gl_minor == 0) {
                        pbo_ok = gl_gles3_pbo_upload_ok(width, height, 1, false, format, type, pixels);
                    }
                    if (pbo_ok) {
                        key = gl_tex_key(grp, tex, gl_tex_sub_key(target, level));
                        if (!vgpu_update_allocation_grow_only(key, owner, bytes, VGPU_KIND_GL_TEXTURE, &prev_bytes)) {
                            t_gl_oom_error = true;
                            return;
                        }
                        track = true;
                    }
                }
            }
        }
    }
    fn(target, level, internalformat, width, height, border, format, type, pixels);
    if (track) {
        gl_reconcile_tex_level(target, level, width, height, 1, false,
                               (GLenum)internalformat, format, type, key, owner, bytes, prev_bytes);
    }
}

static void beta9_glTexImage3D(GLenum target, GLint level, GLint internalformat, GLsizei width, GLsizei height,
                               GLsizei depth, GLint border, GLenum format, GLenum type, const void *pixels) {
    vgpu_ensure_init();
    pfn_glTexImage3D fn = ENSURE_GL_FN(g_real_glTexImage3D, pfn_glTexImage3D, "glTexImage3D");
    if (fn == NULL) return;
    uint64_t key = 0, owner = 0, bytes = 0, prev_bytes = 0;
    bool track = false;
    if (vgpu_is_enabled()) {
        bool is_gles = false;
        int gl_major = 0, gl_minor = 0;
        bool has_ver = gl_parse_context_version(&is_gles, &gl_major, &gl_minor);
        bool is_desktop = has_ver && !is_gles;
        bool allow_compressed = is_desktop;
        if (gl_valid_teximage3d_target(target) &&
            level >= 0 && level < 255 && border == 0 && width >= 0 && height >= 0 && depth >= 0 &&
            !(target == GL_TEXTURE_CUBE_MAP_ARRAY && (width != height || (depth % 6) != 0)) &&
            !(target == GL_TEXTURE_3D && gl_is_depth_or_stencil_format((GLenum)internalformat)) &&
            gl_is_valid_internalformat((GLenum)internalformat, false) &&
            gl_is_valid_pixel_format_type((GLenum)internalformat, format, type, is_desktop, gl_major, gl_minor, allow_compressed)) {
            GLuint tex = gl_bound_object(texture_binding_for_target(target));
            if (tex != 0) {
                uint32_t grp = gl_current_share_group();
                owner = gl_tex_owner(grp, tex);
                if (!gl_imm_has(g_gl_imm_texs, owner)) {
                    bytes = gl_level_actual_bytes(width, height, depth, 1, (GLenum)internalformat, format, type);
                    bool pbo_ok = true;
                    if (is_gles && gl_major == 3 && gl_minor == 0) {
                        pbo_ok = gl_gles3_pbo_upload_ok(width, height, depth, true, format, type, pixels);
                    }
                    if (pbo_ok) {
                        key = gl_tex_key(grp, tex, gl_tex_sub_key(target, level));
                        if (!vgpu_update_allocation_grow_only(key, owner, bytes, VGPU_KIND_GL_TEXTURE, &prev_bytes)) {
                            t_gl_oom_error = true;
                            return;
                        }
                        track = true;
                    }
                }
            }
        }
    }
    fn(target, level, internalformat, width, height, depth, border, format, type, pixels);
    if (track) {
        gl_reconcile_tex_level(target, level, width, height, depth, true,
                               (GLenum)internalformat, format, type, key, owner, bytes, prev_bytes);
    }
}

static void beta9_glCopyTexImage2D(GLenum target, GLint level, GLenum internalformat,
                                   GLint x, GLint y, GLsizei width, GLsizei height, GLint border) {
    vgpu_ensure_init();
    pfn_glCopyTexImage2D fn = ENSURE_GL_FN(g_real_glCopyTexImage2D, pfn_glCopyTexImage2D, "glCopyTexImage2D");
    if (fn == NULL) return;
    uint64_t key = 0, owner = 0, bytes = 0, prev_bytes = 0;
    bool track = false;
    if (vgpu_is_enabled()) {
        bool is_gles = false;
        int gl_major = 0, gl_minor = 0;
        bool has_ver = gl_parse_context_version(&is_gles, &gl_major, &gl_minor);
        bool is_desktop = has_ver && !is_gles;
        uint64_t bw = 0, bh = 0, bb = 0;
        bool fmt_ok;
        if (!is_desktop) {
            fmt_ok = gl_is_valid_gles_copy_tex_format(gl_major, internalformat);
        } else {
            fmt_ok = gl_is_valid_internalformat(internalformat, false) &&
                     !gl_compressed_block_info(internalformat, &bw, &bh, &bb) &&
                     (!gl_is_generic_compressed_format(internalformat) || target != GL_TEXTURE_RECTANGLE);
        }
        if (fmt_ok && gl_valid_teximage2d_target_for_ctx(target, is_desktop) &&
            level >= 0 && level < 255 && border == 0 && width >= 0 && height >= 0 &&
            !(target == GL_TEXTURE_RECTANGLE && level != 0) &&
            !((target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z) && width != height)) {
            GLuint tex = gl_bound_object(texture_binding_for_target(target));
            if (tex != 0) {
                uint32_t grp = gl_current_share_group();
                owner = gl_tex_owner(grp, tex);
                if (!gl_imm_has(g_gl_imm_texs, owner)) {
                    bytes = gl_level_actual_bytes(width, height, 1, 1, internalformat, 0, 0);
                    key = gl_tex_key(grp, tex, gl_tex_sub_key(target, level));
                    if (!vgpu_update_allocation_grow_only(key, owner, bytes, VGPU_KIND_GL_TEXTURE, &prev_bytes)) {
                        t_gl_oom_error = true;
                        return;
                    }
                    track = true;
                }
            }
        }
    }
    fn(target, level, internalformat, x, y, width, height, border);
    if (track) {
        gl_reconcile_tex_level(target, level, width, height, 1, false,
                               internalformat, 0, 0, key, owner, bytes, prev_bytes);
    }
}

static void beta9_glTexImage2DMultisample(GLenum target, GLsizei samples, GLenum internalformat,
                                          GLsizei width, GLsizei height, GLboolean fixedsamplelocations) {
    vgpu_ensure_init();
    pfn_glTexImage2DMultisample fn = ENSURE_GL_FN(g_real_glTexImage2DMultisample, pfn_glTexImage2DMultisample, "glTexImage2DMultisample");
    if (fn == NULL) return;
    uint64_t key = 0, owner = 0, bytes = 0, reserved = 0;
    bool track = false;
    if (vgpu_is_enabled() && target == GL_TEXTURE_2D_MULTISAMPLE &&
        samples > 0 && width >= 0 && height >= 0 &&
        gl_is_valid_renderbuffer_format(internalformat)) {
        GLuint tex = gl_bound_object(GL_TEXTURE_BINDING_2D_MULTISAMPLE);
        if (tex != 0) {
            uint32_t grp = gl_current_share_group();
            owner = gl_tex_owner(grp, tex);
            if (!gl_imm_has(g_gl_imm_texs, owner)) {
                bytes = gl_texture_storage_bytes(target, 1, internalformat, width, height, 1, samples);
                key = gl_tex_key(grp, tex, 0xFFFEU);
                if (!vgpu_reserve_owner_delta(owner, bytes, VGPU_KIND_GL_TEXTURE, &reserved)) {
                    t_gl_oom_error = true;
                    return;
                }
                track = true;
            }
        }
    }
    fn(target, samples, internalformat, width, height, fixedsamplelocations);
    if (track) {
        GLint aw = -1, ah = -1, as = -1, afmt = 0;
        gl_query_status_t st = gl_query_tex_level_info(target, 0, false, true, &aw, &ah, NULL, &as, &afmt);
        if (st == GL_QUERY_OK) {
            if ((aw == 0 || ah == 0) && (width == 0 || height == 0)) {
                vgpu_commit_owner_replacement(key, owner, 0, reserved, VGPU_KIND_GL_TEXTURE);
            } else if (aw == width && ah == height && as >= samples) {
                uint64_t actual = (afmt > 0) ? gl_level_actual_bytes(aw, ah, 1, as, (GLenum)afmt, 0, 0) : bytes;
                vgpu_commit_owner_replacement(key, owner, actual, reserved, VGPU_KIND_GL_TEXTURE);
            } else {
                vgpu_rollback_memory(reserved);
            }
        } else if (st == GL_QUERY_UNSUPPORTED) {
            vgpu_commit_owner_replacement(key, owner, bytes, reserved, VGPU_KIND_GL_TEXTURE);
        } else {
            vgpu_rollback_memory(reserved);
        }
    }
}

static void beta9_glTexImage3DMultisample(GLenum target, GLsizei samples, GLenum internalformat,
                                          GLsizei width, GLsizei height, GLsizei depth, GLboolean fixedsamplelocations) {
    vgpu_ensure_init();
    pfn_glTexImage3DMultisample fn = ENSURE_GL_FN(g_real_glTexImage3DMultisample, pfn_glTexImage3DMultisample, "glTexImage3DMultisample");
    if (fn == NULL) return;
    uint64_t key = 0, owner = 0, bytes = 0, reserved = 0;
    bool track = false;
    if (vgpu_is_enabled() && target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY &&
        samples > 0 && width >= 0 && height >= 0 && depth >= 0 &&
        gl_is_valid_renderbuffer_format(internalformat)) {
        GLuint tex = gl_bound_object(GL_TEXTURE_BINDING_2D_MULTISAMPLE_ARRAY);
        if (tex != 0) {
            uint32_t grp = gl_current_share_group();
            owner = gl_tex_owner(grp, tex);
            if (!gl_imm_has(g_gl_imm_texs, owner)) {
                bytes = gl_texture_storage_bytes(target, 1, internalformat, width, height, depth, samples);
                key = gl_tex_key(grp, tex, 0xFFFEU);
                if (!vgpu_reserve_owner_delta(owner, bytes, VGPU_KIND_GL_TEXTURE, &reserved)) {
                    t_gl_oom_error = true;
                    return;
                }
                track = true;
            }
        }
    }
    fn(target, samples, internalformat, width, height, depth, fixedsamplelocations);
    if (track) {
        GLint aw = -1, ah = -1, ad = -1, as = -1, afmt = 0;
        gl_query_status_t st = gl_query_tex_level_info(target, 0, true, true, &aw, &ah, &ad, &as, &afmt);
        if (st == GL_QUERY_OK) {
            if ((aw == 0 || ah == 0 || ad == 0) && (width == 0 || height == 0 || depth == 0)) {
                vgpu_commit_owner_replacement(key, owner, 0, reserved, VGPU_KIND_GL_TEXTURE);
            } else if (aw == width && ah == height && ad == depth && as >= samples) {
                uint64_t actual = (afmt > 0) ? gl_level_actual_bytes(aw, ah, ad, as, (GLenum)afmt, 0, 0) : bytes;
                vgpu_commit_owner_replacement(key, owner, actual, reserved, VGPU_KIND_GL_TEXTURE);
            } else {
                vgpu_rollback_memory(reserved);
            }
        } else if (st == GL_QUERY_UNSUPPORTED) {
            vgpu_commit_owner_replacement(key, owner, bytes, reserved, VGPU_KIND_GL_TEXTURE);
        } else {
            vgpu_rollback_memory(reserved);
        }
    }
}

static bool gl_compressed_size_matches(GLenum internalformat, GLsizei w, GLsizei h, GLsizei d, GLsizei imageSize) {
    uint64_t bw = 1, bh = 1, bb = 0;
    if (!gl_compressed_block_info(internalformat, &bw, &bh, &bb)) {
        return false;
    }
    if (w == 0 || h == 0 || d == 0) {
        return imageSize == 0;
    }
    uint64_t bx = ((uint64_t)w + bw - 1ULL) / bw;
    uint64_t by = ((uint64_t)h + bh - 1ULL) / bh;
    uint64_t expected = vgpu_mul_sat(vgpu_mul_sat(vgpu_mul_sat(bx, by), (uint64_t)d), bb);
    return (uint64_t)imageSize == expected;
}

static void beta9_glCompressedTexImage2D(GLenum target, GLint level, GLenum internalformat, GLsizei width,
                                         GLsizei height, GLint border, GLsizei imageSize, const void *data) {
    vgpu_ensure_init();
    pfn_glCompressedTexImage2D fn = ENSURE_GL_FN(g_real_glCompressedTexImage2D, pfn_glCompressedTexImage2D, "glCompressedTexImage2D");
    if (fn == NULL) return;
    uint64_t key = 0, owner = 0, prev_bytes = 0;
    bool track = false;
    if (vgpu_is_enabled()) {
        bool is_gles = false;
        int gl_major = 0, gl_minor = 0;
        bool has_ver = gl_parse_context_version(&is_gles, &gl_major, &gl_minor);
        bool is_desktop = has_ver && !is_gles;
        bool gles_old = is_gles && (gl_major < 3 || (gl_major == 3 && gl_minor == 0));
        if (gl_valid_teximage2d_target_for_ctx(target, is_desktop) && target != GL_TEXTURE_RECTANGLE &&
            level >= 0 && level < 255 && border == 0 && width >= 0 && height >= 0 && imageSize >= 0 &&
            !(gles_old && gl_is_desktop_only_compressed(internalformat)) &&
            !((target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z) && width != height) &&
            gl_compressed_size_matches(internalformat, width, height, 1, imageSize)) {
            GLuint tex = gl_bound_object(texture_binding_for_target(target));
            if (tex != 0) {
                uint32_t grp = gl_current_share_group();
                owner = gl_tex_owner(grp, tex);
                if (!gl_imm_has(g_gl_imm_texs, owner)) {
                    bool pbo_ok = true;
                    if (is_gles && gl_major == 3 && gl_minor == 0) {
                        pbo_ok = gl_gles3_compressed_pbo_ok(imageSize, data);
                    }
                    if (pbo_ok) {
                        key = gl_tex_key(grp, tex, gl_tex_sub_key(target, level));
                        if (!vgpu_update_allocation_grow_only(key, owner, (uint64_t)imageSize, VGPU_KIND_GL_TEXTURE, &prev_bytes)) {
                            t_gl_oom_error = true;
                            return;
                        }
                        track = true;
                    }
                }
            }
        }
    }
    fn(target, level, internalformat, width, height, border, imageSize, data);
    if (track) {
        gl_reconcile_tex_level(target, level, width, height, 1, false,
                               internalformat, 0, 0, key, owner, (uint64_t)imageSize, prev_bytes);
    }
}

static void beta9_glCompressedTexImage3D(GLenum target, GLint level, GLenum internalformat, GLsizei width,
                                         GLsizei height, GLsizei depth, GLint border, GLsizei imageSize, const void *data) {
    vgpu_ensure_init();
    pfn_glCompressedTexImage3D fn = ENSURE_GL_FN(g_real_glCompressedTexImage3D, pfn_glCompressedTexImage3D, "glCompressedTexImage3D");
    if (fn == NULL) return;
    uint64_t key = 0, owner = 0, prev_bytes = 0;
    bool track = false;
    if (vgpu_is_enabled()) {
        bool is_gles = false;
        int gl_major = 0, gl_minor = 0;
        bool has_ver = gl_parse_context_version(&is_gles, &gl_major, &gl_minor);
        bool is_desktop = has_ver && !is_gles;
        bool gles_old = is_gles && (gl_major < 3 || (gl_major == 3 && gl_minor == 0));
        if (gl_valid_teximage3d_target(target) &&
            !(target == GL_TEXTURE_3D && !is_desktop) &&
            !(gles_old && gl_is_desktop_only_compressed(internalformat)) &&
            level >= 0 && level < 255 && border == 0 && width >= 0 && height >= 0 && depth >= 0 && imageSize >= 0 &&
            !(target == GL_TEXTURE_CUBE_MAP_ARRAY && (width != height || (depth % 6) != 0)) &&
            gl_compressed_size_matches(internalformat, width, height, depth, imageSize)) {
            GLuint tex = gl_bound_object(texture_binding_for_target(target));
            if (tex != 0) {
                uint32_t grp = gl_current_share_group();
                owner = gl_tex_owner(grp, tex);
                if (!gl_imm_has(g_gl_imm_texs, owner)) {
                    bool pbo_ok = true;
                    if (is_gles && gl_major == 3 && gl_minor == 0) {
                        pbo_ok = gl_gles3_compressed_pbo_ok(imageSize, data);
                    }
                    if (pbo_ok) {
                        key = gl_tex_key(grp, tex, gl_tex_sub_key(target, level));
                        if (!vgpu_update_allocation_grow_only(key, owner, (uint64_t)imageSize, VGPU_KIND_GL_TEXTURE, &prev_bytes)) {
                            t_gl_oom_error = true;
                            return;
                        }
                        track = true;
                    }
                }
            }
        }
    }
    fn(target, level, internalformat, width, height, depth, border, imageSize, data);
    if (track) {
        gl_reconcile_tex_level(target, level, width, height, depth, true,
                               internalformat, 0, 0, key, owner, (uint64_t)imageSize, prev_bytes);
    }
}

static void beta9_glTexStorage2D_common(pfn_glTexStorage2D fn, GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height) {
    if (fn == NULL) return;
    uint64_t key = 0, owner = 0, bytes = 0, reserved = 0;
    bool track = false;
    if (vgpu_is_enabled() && gl_valid_texstorage2d_target(target) &&
        levels > 0 && width > 0 && height > 0 &&
        !(target == GL_TEXTURE_CUBE_MAP && width != height) &&
        levels <= gl_max_mip_levels_for_target(target, width, height, 1) &&
        gl_is_valid_internalformat(internalformat, true)) {
        GLuint tex = gl_bound_object(texture_binding_for_target(target));
        if (tex != 0) {
            uint32_t grp = gl_current_share_group();
            owner = gl_tex_owner(grp, tex);
            if (!gl_imm_has(g_gl_imm_texs, owner)) {
                bytes = gl_texture_storage_bytes(target, levels, internalformat, width, height, 1, 1);
                key = gl_tex_key(grp, tex, 0xFFFFU);
                if (!vgpu_reserve_owner_delta(owner, bytes, VGPU_KIND_GL_TEXTURE, &reserved)) {
                    t_gl_oom_error = true;
                    return;
                }
                track = true;
            }
        }
    }
    fn(target, levels, internalformat, width, height);
    if (track) {
        /* GL_TEXTURE_IMMUTABLE_FORMAT is core to glTexStorage*; verify driver accepted it */
        if (gl_query_tex_immutable(target)) {
            vgpu_commit_owner_replacement(key, owner, bytes, reserved, VGPU_KIND_GL_TEXTURE);
            gl_imm_mark(g_gl_imm_texs, &g_gl_imm_tex_count, owner);
        } else {
            vgpu_rollback_memory(reserved);
        }
    }
}

static void beta9_glTexStorage2D(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height) {
    vgpu_ensure_init();
    beta9_glTexStorage2D_common(ENSURE_GL_FN(g_real_glTexStorage2D, pfn_glTexStorage2D, "glTexStorage2D"), target, levels, internalformat, width, height);
}

static void beta9_glTexStorage2DEXT(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height) {
    vgpu_ensure_init();
    beta9_glTexStorage2D_common(ENSURE_GL_FN(g_real_glTexStorage2DEXT, pfn_glTexStorage2D, "glTexStorage2DEXT"), target, levels, internalformat, width, height);
}

static void beta9_glTexStorage3D_common(pfn_glTexStorage3D fn, GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth) {
    if (fn == NULL) return;
    uint64_t key = 0, owner = 0, bytes = 0, reserved = 0;
    bool track = false;
    if (vgpu_is_enabled() && gl_valid_texstorage3d_target(target) &&
        levels > 0 && width > 0 && height > 0 && depth > 0 &&
        !(target == GL_TEXTURE_CUBE_MAP_ARRAY && (width != height || (depth % 6) != 0)) &&
        levels <= gl_max_mip_levels_for_target(target, width, height, depth) &&
        gl_is_valid_internalformat(internalformat, true)) {
        GLuint tex = gl_bound_object(texture_binding_for_target(target));
        if (tex != 0) {
            uint32_t grp = gl_current_share_group();
            owner = gl_tex_owner(grp, tex);
            if (!gl_imm_has(g_gl_imm_texs, owner)) {
                bytes = gl_texture_storage_bytes(target, levels, internalformat, width, height, depth, 1);
                key = gl_tex_key(grp, tex, 0xFFFFU);
                if (!vgpu_reserve_owner_delta(owner, bytes, VGPU_KIND_GL_TEXTURE, &reserved)) {
                    t_gl_oom_error = true;
                    return;
                }
                track = true;
            }
        }
    }
    fn(target, levels, internalformat, width, height, depth);
    if (track) {
        if (gl_query_tex_immutable(target)) {
            vgpu_commit_owner_replacement(key, owner, bytes, reserved, VGPU_KIND_GL_TEXTURE);
            gl_imm_mark(g_gl_imm_texs, &g_gl_imm_tex_count, owner);
        } else {
            vgpu_rollback_memory(reserved);
        }
    }
}

static void beta9_glTexStorage3D(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth) {
    vgpu_ensure_init();
    beta9_glTexStorage3D_common(ENSURE_GL_FN(g_real_glTexStorage3D, pfn_glTexStorage3D, "glTexStorage3D"), target, levels, internalformat, width, height, depth);
}

static void beta9_glTexStorage3DEXT(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth) {
    vgpu_ensure_init();
    beta9_glTexStorage3D_common(ENSURE_GL_FN(g_real_glTexStorage3DEXT, pfn_glTexStorage3D, "glTexStorage3DEXT"), target, levels, internalformat, width, height, depth);
}

static void beta9_glTexStorage2DMultisample(GLenum target, GLsizei samples, GLenum internalformat,
                                           GLsizei width, GLsizei height, GLboolean fixedsamplelocations) {
    vgpu_ensure_init();
    pfn_glTexStorage2DMultisample fn = ENSURE_GL_FN(g_real_glTexStorage2DMultisample, pfn_glTexStorage2DMultisample, "glTexStorage2DMultisample");
    if (fn == NULL) return;
    uint64_t key = 0, owner = 0, bytes = 0, reserved = 0;
    bool track = false;
    if (vgpu_is_enabled() && target == GL_TEXTURE_2D_MULTISAMPLE &&
        samples > 0 && width > 0 && height > 0 &&
        gl_is_valid_internalformat(internalformat, true)) {
        GLuint tex = gl_bound_object(GL_TEXTURE_BINDING_2D_MULTISAMPLE);
        if (tex != 0) {
            uint32_t grp = gl_current_share_group();
            owner = gl_tex_owner(grp, tex);
            if (!gl_imm_has(g_gl_imm_texs, owner)) {
                bytes = gl_texture_storage_bytes(target, 1, internalformat, width, height, 1, samples);
                key = gl_tex_key(grp, tex, 0xFFFFU);
                if (!vgpu_reserve_owner_delta(owner, bytes, VGPU_KIND_GL_TEXTURE, &reserved)) {
                    t_gl_oom_error = true;
                    return;
                }
                track = true;
            }
        }
    }
    fn(target, samples, internalformat, width, height, fixedsamplelocations);
    if (track) {
        if (gl_query_tex_immutable(target)) {
            vgpu_commit_owner_replacement(key, owner, bytes, reserved, VGPU_KIND_GL_TEXTURE);
            gl_imm_mark(g_gl_imm_texs, &g_gl_imm_tex_count, owner);
        } else {
            vgpu_rollback_memory(reserved);
        }
    }
}

static void beta9_glTexStorage3DMultisample(GLenum target, GLsizei samples, GLenum internalformat,
                                           GLsizei width, GLsizei height, GLsizei depth, GLboolean fixedsamplelocations) {
    vgpu_ensure_init();
    pfn_glTexStorage3DMultisample fn = ENSURE_GL_FN(g_real_glTexStorage3DMultisample, pfn_glTexStorage3DMultisample, "glTexStorage3DMultisample");
    if (fn == NULL) return;
    uint64_t key = 0, owner = 0, bytes = 0, reserved = 0;
    bool track = false;
    if (vgpu_is_enabled() && target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY &&
        samples > 0 && width > 0 && height > 0 && depth > 0 &&
        gl_is_valid_internalformat(internalformat, true)) {
        GLuint tex = gl_bound_object(GL_TEXTURE_BINDING_2D_MULTISAMPLE_ARRAY);
        if (tex != 0) {
            uint32_t grp = gl_current_share_group();
            owner = gl_tex_owner(grp, tex);
            if (!gl_imm_has(g_gl_imm_texs, owner)) {
                bytes = gl_texture_storage_bytes(target, 1, internalformat, width, height, depth, samples);
                key = gl_tex_key(grp, tex, 0xFFFFU);
                if (!vgpu_reserve_owner_delta(owner, bytes, VGPU_KIND_GL_TEXTURE, &reserved)) {
                    t_gl_oom_error = true;
                    return;
                }
                track = true;
            }
        }
    }
    fn(target, samples, internalformat, width, height, depth, fixedsamplelocations);
    if (track) {
        if (gl_query_tex_immutable(target)) {
            vgpu_commit_owner_replacement(key, owner, bytes, reserved, VGPU_KIND_GL_TEXTURE);
            gl_imm_mark(g_gl_imm_texs, &g_gl_imm_tex_count, owner);
        } else {
            vgpu_rollback_memory(reserved);
        }
    }
}

static void beta9_glTextureStorage2D(GLuint texture, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height) {
    vgpu_ensure_init();
    pfn_glTextureStorage2D fn = ENSURE_GL_FN(g_real_glTextureStorage2D, pfn_glTextureStorage2D, "glTextureStorage2D");
    if (fn == NULL) return;
    uint64_t key = 0, owner = 0, bytes = 0, reserved = 0;
    bool track = false;
    if (vgpu_is_enabled() && texture != 0 && levels > 0 && width > 0 && height > 0 &&
        gl_is_valid_internalformat(internalformat, true)) {
        GLenum target = gl_dsa_texture_target(texture, GL_TEXTURE_2D);
        if (gl_valid_texstorage2d_target(target) &&
            !(target == GL_TEXTURE_CUBE_MAP && width != height) &&
            levels <= gl_max_mip_levels_for_target(target, width, height, 1)) {
            uint32_t grp = gl_current_share_group();
            owner = gl_tex_owner(grp, texture);
            if (!gl_imm_has(g_gl_imm_texs, owner)) {
                bytes = gl_texture_storage_bytes(target, levels, internalformat, width, height, 1, 1);
                key = gl_tex_key(grp, texture, 0xFFFFU);
                if (!vgpu_reserve_owner_delta(owner, bytes, VGPU_KIND_GL_TEXTURE, &reserved)) {
                    t_gl_oom_error = true;
                    return;
                }
                track = true;
            }
        }
    }
    fn(texture, levels, internalformat, width, height);
    if (track) {
        if (gl_query_dsa_tex_immutable(texture)) {
            vgpu_commit_owner_replacement(key, owner, bytes, reserved, VGPU_KIND_GL_TEXTURE);
            gl_imm_mark(g_gl_imm_texs, &g_gl_imm_tex_count, owner);
        } else {
            vgpu_rollback_memory(reserved);
        }
    }
}

static void beta9_glTextureStorage3D(GLuint texture, GLsizei levels, GLenum internalformat,
                                     GLsizei width, GLsizei height, GLsizei depth) {
    vgpu_ensure_init();
    pfn_glTextureStorage3D fn = ENSURE_GL_FN(g_real_glTextureStorage3D, pfn_glTextureStorage3D, "glTextureStorage3D");
    if (fn == NULL) return;
    uint64_t key = 0, owner = 0, bytes = 0, reserved = 0;
    bool track = false;
    if (vgpu_is_enabled() && texture != 0 && levels > 0 && width > 0 && height > 0 && depth > 0 &&
        gl_is_valid_internalformat(internalformat, true)) {
        GLenum target = gl_dsa_texture_target(texture, GL_TEXTURE_3D);
        if (gl_valid_texstorage3d_target(target) &&
            !(target == GL_TEXTURE_CUBE_MAP_ARRAY && (width != height || (depth % 6) != 0)) &&
            levels <= gl_max_mip_levels_for_target(target, width, height, depth)) {
            uint32_t grp = gl_current_share_group();
            owner = gl_tex_owner(grp, texture);
            if (!gl_imm_has(g_gl_imm_texs, owner)) {
                bytes = gl_texture_storage_bytes(target, levels, internalformat, width, height, depth, 1);
                key = gl_tex_key(grp, texture, 0xFFFFU);
                if (!vgpu_reserve_owner_delta(owner, bytes, VGPU_KIND_GL_TEXTURE, &reserved)) {
                    t_gl_oom_error = true;
                    return;
                }
                track = true;
            }
        }
    }
    fn(texture, levels, internalformat, width, height, depth);
    if (track) {
        if (gl_query_dsa_tex_immutable(texture)) {
            vgpu_commit_owner_replacement(key, owner, bytes, reserved, VGPU_KIND_GL_TEXTURE);
            gl_imm_mark(g_gl_imm_texs, &g_gl_imm_tex_count, owner);
        } else {
            vgpu_rollback_memory(reserved);
        }
    }
}

static void beta9_glTextureStorage2DMultisample(GLuint texture, GLsizei samples, GLenum internalformat,
                                                GLsizei width, GLsizei height, GLboolean fixedsamplelocations) {
    vgpu_ensure_init();
    pfn_glTextureStorage2DMultisample fn = ENSURE_GL_FN(g_real_glTextureStorage2DMultisample, pfn_glTextureStorage2DMultisample, "glTextureStorage2DMultisample");
    if (fn == NULL) return;
    uint64_t key = 0, owner = 0, bytes = 0, reserved = 0;
    bool track = false;
    if (vgpu_is_enabled() && texture != 0 && samples > 0 && width > 0 && height > 0 &&
        gl_is_valid_internalformat(internalformat, true)) {
        GLenum target = gl_dsa_texture_target(texture, GL_TEXTURE_2D_MULTISAMPLE);
        if (target == GL_TEXTURE_2D_MULTISAMPLE) {
            uint32_t grp = gl_current_share_group();
            owner = gl_tex_owner(grp, texture);
            if (!gl_imm_has(g_gl_imm_texs, owner)) {
                bytes = gl_texture_storage_bytes(target, 1, internalformat, width, height, 1, samples);
                key = gl_tex_key(grp, texture, 0xFFFFU);
                if (!vgpu_reserve_owner_delta(owner, bytes, VGPU_KIND_GL_TEXTURE, &reserved)) {
                    t_gl_oom_error = true;
                    return;
                }
                track = true;
            }
        }
    }
    fn(texture, samples, internalformat, width, height, fixedsamplelocations);
    if (track) {
        if (gl_query_dsa_tex_immutable(texture)) {
            vgpu_commit_owner_replacement(key, owner, bytes, reserved, VGPU_KIND_GL_TEXTURE);
            gl_imm_mark(g_gl_imm_texs, &g_gl_imm_tex_count, owner);
        } else {
            vgpu_rollback_memory(reserved);
        }
    }
}

static void beta9_glTextureStorage3DMultisample(GLuint texture, GLsizei samples, GLenum internalformat,
                                                GLsizei width, GLsizei height, GLsizei depth, GLboolean fixedsamplelocations) {
    vgpu_ensure_init();
    pfn_glTextureStorage3DMultisample fn = ENSURE_GL_FN(g_real_glTextureStorage3DMultisample, pfn_glTextureStorage3DMultisample, "glTextureStorage3DMultisample");
    if (fn == NULL) return;
    uint64_t key = 0, owner = 0, bytes = 0, reserved = 0;
    bool track = false;
    if (vgpu_is_enabled() && texture != 0 && samples > 0 && width > 0 && height > 0 && depth > 0 &&
        gl_is_valid_internalformat(internalformat, true)) {
        GLenum target = gl_dsa_texture_target(texture, GL_TEXTURE_2D_MULTISAMPLE_ARRAY);
        if (target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY) {
            uint32_t grp = gl_current_share_group();
            owner = gl_tex_owner(grp, texture);
            if (!gl_imm_has(g_gl_imm_texs, owner)) {
                bytes = gl_texture_storage_bytes(target, 1, internalformat, width, height, depth, samples);
                key = gl_tex_key(grp, texture, 0xFFFFU);
                if (!vgpu_reserve_owner_delta(owner, bytes, VGPU_KIND_GL_TEXTURE, &reserved)) {
                    t_gl_oom_error = true;
                    return;
                }
                track = true;
            }
        }
    }
    fn(texture, samples, internalformat, width, height, depth, fixedsamplelocations);
    if (track) {
        if (gl_query_dsa_tex_immutable(texture)) {
            vgpu_commit_owner_replacement(key, owner, bytes, reserved, VGPU_KIND_GL_TEXTURE);
            gl_imm_mark(g_gl_imm_texs, &g_gl_imm_tex_count, owner);
        } else {
            vgpu_rollback_memory(reserved);
        }
    }
}

static void beta9_glDeleteTextures(GLsizei n, const GLuint *textures) {
    vgpu_ensure_init();
    /* Batch-release BEFORE driver delete to prevent ID-reuse races & O(n*N) lock scans */
    if (vgpu_is_enabled() && textures != NULL && n > 0) {
        uint32_t grp = gl_current_share_group();
        uint64_t batch[256];
        size_t count = 0;
        for (GLsizei i = 0; i < n; i++) {
            if (textures[i] != 0) {
                uint64_t owner = gl_tex_owner(grp, textures[i]);
                gl_imm_clear(g_gl_imm_texs, &g_gl_imm_tex_count, owner);
                batch[count++] = owner;
                if (count == 256) {
                    vgpu_release_by_owners(batch, count, VGPU_KIND_GL_TEXTURE);
                    count = 0;
                }
            }
        }
        if (count > 0) {
            vgpu_release_by_owners(batch, count, VGPU_KIND_GL_TEXTURE);
        }
    }
    pfn_glDeleteTextures fn = ENSURE_GL_FN(g_real_glDeleteTextures, pfn_glDeleteTextures, "glDeleteTextures");
    if (fn != NULL) {
        fn(n, textures);
    }
}

/* Renderbuffer allocations */

static void gl_reconcile_renderbuffer(GLenum target, GLuint rb, bool dsa,
                                      GLsizei width, GLsizei height, GLsizei samples,
                                      uint64_t key, uint32_t grp, uint64_t new_bytes, uint64_t prev_bytes) {
    GLint aw = -1, ah = -1, as = 0, afmt = 0;
    bool samples_queried = false;
    if (gl_query_renderbuffer_state(target, rb, dsa, samples > 0, &aw, &ah, &as, &samples_queried, &afmt)) {
        if (aw == 0 || ah == 0) {
            if (width == 0 || height == 0) {
                vgpu_force_update_allocation(key, grp, 0, VGPU_KIND_GL_RENDERBUFFER);
            } else {
                vgpu_force_update_allocation(key, grp, prev_bytes, VGPU_KIND_GL_RENDERBUFFER);
            }
        } else if (aw == width && ah == height && (samples <= 0 || !samples_queried || as >= samples)) {
            GLint eff_samples = samples_queried ? as : samples;
            uint64_t actual = (afmt > 0) ? gl_level_actual_bytes(aw, ah, 1, eff_samples, (GLenum)afmt, 0, 0) : new_bytes;
            vgpu_force_update_allocation(key, grp, actual, VGPU_KIND_GL_RENDERBUFFER);
        } else {
            vgpu_force_update_allocation(key, grp, prev_bytes, VGPU_KIND_GL_RENDERBUFFER);
        }
    } else {
        vgpu_force_update_allocation(key, grp, prev_bytes, VGPU_KIND_GL_RENDERBUFFER);
    }
}

static void beta9_glRenderbufferStorage(GLenum target, GLenum internalformat, GLsizei width, GLsizei height) {
    vgpu_ensure_init();
    pfn_glRenderbufferStorage fn = ENSURE_GL_FN(g_real_glRenderbufferStorage, pfn_glRenderbufferStorage, "glRenderbufferStorage");
    if (fn == NULL) return;
    GLuint rb = 0;
    uint32_t grp = 0;
    uint64_t bytes = 0, prev_bytes = 0;
    bool track = false;
    if (vgpu_is_enabled() && target == GL_RENDERBUFFER && width >= 0 && height >= 0 &&
        gl_is_valid_renderbuffer_format(internalformat)) {
        rb = gl_bound_object(GL_RENDERBUFFER_BINDING);
        if (rb != 0) {
            grp = gl_current_share_group();
            bytes = vgpu_mul_sat(vgpu_mul_sat((uint64_t)width, (uint64_t)height),
                                 gl_bytes_per_pixel(internalformat, 0, 0));
            if (!vgpu_update_allocation_grow_only(gl_buf_key(grp, rb), grp, bytes, VGPU_KIND_GL_RENDERBUFFER, &prev_bytes)) {
                t_gl_oom_error = true;
                return;
            }
            track = true;
        }
    }
    fn(target, internalformat, width, height);
    if (track) {
        gl_reconcile_renderbuffer(target, rb, false, width, height, 0, gl_buf_key(grp, rb), grp, bytes, prev_bytes);
    }
}

static void beta9_glRenderbufferStorageMultisample(GLenum target, GLsizei samples, GLenum internalformat,
                                                   GLsizei width, GLsizei height) {
    vgpu_ensure_init();
    pfn_glRenderbufferStorageMultisample fn = ENSURE_GL_FN(g_real_glRenderbufferStorageMultisample, pfn_glRenderbufferStorageMultisample, "glRenderbufferStorageMultisample");
    if (fn == NULL) return;
    GLuint rb = 0;
    uint32_t grp = 0;
    uint64_t bytes = 0, prev_bytes = 0;
    bool track = false;
    if (vgpu_is_enabled() && target == GL_RENDERBUFFER && samples >= 0 && width >= 0 && height >= 0 &&
        gl_is_valid_renderbuffer_format(internalformat)) {
        rb = gl_bound_object(GL_RENDERBUFFER_BINDING);
        if (rb != 0) {
            grp = gl_current_share_group();
            uint64_t mult = (samples > 1) ? (uint64_t)samples : 1ULL;
            bytes = vgpu_mul_sat(
                vgpu_mul_sat(vgpu_mul_sat((uint64_t)width, (uint64_t)height), mult),
                gl_bytes_per_pixel(internalformat, 0, 0));
            if (!vgpu_update_allocation_grow_only(gl_buf_key(grp, rb), grp, bytes, VGPU_KIND_GL_RENDERBUFFER, &prev_bytes)) {
                t_gl_oom_error = true;
                return;
            }
            track = true;
        }
    }
    fn(target, samples, internalformat, width, height);
    if (track) {
        gl_reconcile_renderbuffer(target, rb, false, width, height, samples, gl_buf_key(grp, rb), grp, bytes, prev_bytes);
    }
}

static void beta9_glNamedRenderbufferStorage(GLuint renderbuffer, GLenum internalformat, GLsizei width, GLsizei height) {
    vgpu_ensure_init();
    pfn_glNamedRenderbufferStorage fn = ENSURE_GL_FN(g_real_glNamedRenderbufferStorage, pfn_glNamedRenderbufferStorage, "glNamedRenderbufferStorage");
    if (fn == NULL) return;
    uint32_t grp = 0;
    uint64_t bytes = 0, prev_bytes = 0;
    bool track = false;
    if (vgpu_is_enabled() && renderbuffer != 0 && width >= 0 && height >= 0 &&
        gl_is_valid_renderbuffer_format(internalformat)) {
        grp = gl_current_share_group();
        bytes = vgpu_mul_sat(vgpu_mul_sat((uint64_t)width, (uint64_t)height),
                             gl_bytes_per_pixel(internalformat, 0, 0));
        if (!vgpu_update_allocation_grow_only(gl_buf_key(grp, renderbuffer), grp, bytes, VGPU_KIND_GL_RENDERBUFFER, &prev_bytes)) {
            t_gl_oom_error = true;
            return;
        }
        track = true;
    }
    fn(renderbuffer, internalformat, width, height);
    if (track) {
        gl_reconcile_renderbuffer(GL_RENDERBUFFER, renderbuffer, true, width, height, 0, gl_buf_key(grp, renderbuffer), grp, bytes, prev_bytes);
    }
}

static void beta9_glNamedRenderbufferStorageMultisample(GLuint renderbuffer, GLsizei samples, GLenum internalformat,
                                                        GLsizei width, GLsizei height) {
    vgpu_ensure_init();
    pfn_glNamedRenderbufferStorageMultisample fn = ENSURE_GL_FN(g_real_glNamedRenderbufferStorageMultisample, pfn_glNamedRenderbufferStorageMultisample, "glNamedRenderbufferStorageMultisample");
    if (fn == NULL) return;
    uint32_t grp = 0;
    uint64_t bytes = 0, prev_bytes = 0;
    bool track = false;
    if (vgpu_is_enabled() && renderbuffer != 0 && samples >= 0 && width >= 0 && height >= 0 &&
        gl_is_valid_renderbuffer_format(internalformat)) {
        grp = gl_current_share_group();
        uint64_t mult = (samples > 1) ? (uint64_t)samples : 1ULL;
        bytes = vgpu_mul_sat(
            vgpu_mul_sat(vgpu_mul_sat((uint64_t)width, (uint64_t)height), mult),
            gl_bytes_per_pixel(internalformat, 0, 0));
        if (!vgpu_update_allocation_grow_only(gl_buf_key(grp, renderbuffer), grp, bytes, VGPU_KIND_GL_RENDERBUFFER, &prev_bytes)) {
            t_gl_oom_error = true;
            return;
        }
        track = true;
    }
    fn(renderbuffer, samples, internalformat, width, height);
    if (track) {
        gl_reconcile_renderbuffer(GL_RENDERBUFFER, renderbuffer, true, width, height, samples, gl_buf_key(grp, renderbuffer), grp, bytes, prev_bytes);
    }
}

static void beta9_glDeleteRenderbuffers(GLsizei n, const GLuint *renderbuffers) {
    vgpu_ensure_init();
    if (vgpu_is_enabled() && renderbuffers != NULL && n > 0) {
        uint32_t grp = gl_current_share_group();
        for (GLsizei i = 0; i < n; i++) {
            if (renderbuffers[i] != 0) {
                (void)vgpu_release_allocation(gl_buf_key(grp, renderbuffers[i]), 0, VGPU_KIND_GL_RENDERBUFFER);
            }
        }
    }
    pfn_glDeleteRenderbuffers fn = ENSURE_GL_FN(g_real_glDeleteRenderbuffers, pfn_glDeleteRenderbuffers, "glDeleteRenderbuffers");
    if (fn != NULL) {
        fn(n, renderbuffers);
    }
}

/* Optional render & compute throttling hooks (active only when sm_limit < 100) */

static void beta9_glFlush(void) {
    vgpu_ensure_init();
    pfn_glFlush fn = ENSURE_GL_FN(g_real_glFlush, pfn_glFlush, "glFlush");
    if (fn != NULL) fn();
    gl_throttle_submit(1, 4, false, 0);
}

static void beta9_glFinish(void) {
    vgpu_ensure_init();
    pfn_glFinish fn = ENSURE_GL_FN(g_real_glFinish, pfn_glFinish, "glFinish");
    if (fn == NULL) return;
    if (vgpu_is_enabled() && vgpu_sm_limit_percent() < 100) {
        uint64_t t0 = vgpu_monotonic_ns();
        fn();
        uint64_t t1 = vgpu_monotonic_ns();
        gl_throttle_submit(1, 1, true, (t1 > t0) ? (t1 - t0) : 0);
        return;
    }
    fn();
}

static void beta9_glDispatchCompute(GLuint num_groups_x, GLuint num_groups_y, GLuint num_groups_z) {
    vgpu_ensure_init();
    pfn_glDispatchCompute fn = ENSURE_GL_FN(g_real_glDispatchCompute, pfn_glDispatchCompute, "glDispatchCompute");
    if (fn == NULL) return;
    fn(num_groups_x, num_groups_y, num_groups_z);
    uint64_t groups = vgpu_mul_sat(
        vgpu_mul_sat((uint64_t)(num_groups_x ? num_groups_x : 1), (uint64_t)(num_groups_y ? num_groups_y : 1)),
        (uint64_t)(num_groups_z ? num_groups_z : 1));
    gl_throttle_submit(groups, 64, false, 0);
}

static void beta9_glDispatchComputeIndirect(ptrdiff_t indirect) {
    vgpu_ensure_init();
    pfn_glDispatchComputeIndirect fn = ENSURE_GL_FN(g_real_glDispatchComputeIndirect, pfn_glDispatchComputeIndirect, "glDispatchComputeIndirect");
    if (fn == NULL) return;
    fn(indirect);
    gl_throttle_submit(64, 64, false, 0);
}

static EGLBoolean beta9_eglSwapBuffers(EGLDisplay dpy, EGLSurface surface) {
    vgpu_ensure_init();
    pfn_eglSwapBuffers fn = ENSURE_GL_FN(g_real_eglSwapBuffers, pfn_eglSwapBuffers, "eglSwapBuffers");
    if (fn == NULL) return 0;
    if (vgpu_is_enabled() && vgpu_sm_limit_percent() < 100) {
        /* Time swap directly without calling desktop libGL glFinish on an EGL/GLES context */
        uint64_t t0 = vgpu_monotonic_ns();
        EGLBoolean ok = fn(dpy, surface);
        if (ok) {
            uint64_t t1 = vgpu_monotonic_ns();
            gl_throttle_submit(4, 1, true, (t1 > t0) ? (t1 - t0) : 0);
        }
        return ok;
    }
    return fn(dpy, surface);
}

static void beta9_glXSwapBuffers(void *dpy, GLXDrawable drawable) {
    vgpu_ensure_init();
    pfn_glXSwapBuffers fn = ENSURE_GL_FN(g_real_glXSwapBuffers, pfn_glXSwapBuffers, "glXSwapBuffers");
    if (fn == NULL) return;
    if (vgpu_is_enabled() && vgpu_sm_limit_percent() < 100) {
        uint64_t t0 = vgpu_monotonic_ns();
        fn(dpy, drawable);
        uint64_t t1 = vgpu_monotonic_ns();
        gl_throttle_submit(4, 1, true, (t1 > t0) ? (t1 - t0) : 0);
        return;
    }
    fn(dpy, drawable);
}

/* -------------------------------------------------------------------------
 * eglGetProcAddress / glXGetProcAddress(ARB) / dlsym dispatch
 * ------------------------------------------------------------------------- */

static void *beta9_eglGetProcAddress(const char *procname);
static void *beta9_glXGetProcAddress(const unsigned char *procName);
static void *beta9_glXGetProcAddressARB(const unsigned char *procName);

#define SAVE_GL_REAL_AND_RETURN(field, type, hook_fn)           \
    do {                                                        \
        if (real_fn != NULL && !vgpu_is_self_addr(real_fn)) {   \
            if (GL_LOAD_FN(field) == NULL) {                    \
                GL_STORE_FN(field, (type)real_fn);              \
            }                                                   \
        }                                                       \
        return (void *)(hook_fn);                               \
    } while (0)

void *vgpu_lookup_gl_hook(const char *symbol, void *real_fn) {
    if (symbol == NULL) return NULL;

    if (strcmp(symbol, "eglGetProcAddress") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_eglGetProcAddress, pfn_eglGetProcAddress, beta9_eglGetProcAddress);
    }
    if (strcmp(symbol, "glXGetProcAddress") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glXGetProcAddress, pfn_glXGetProcAddress, beta9_glXGetProcAddress);
    }
    if (strcmp(symbol, "glXGetProcAddressARB") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glXGetProcAddressARB, pfn_glXGetProcAddress, beta9_glXGetProcAddressARB);
    }
    if (strcmp(symbol, "eglGetCurrentContext") == 0) {
        if (real_fn != NULL && !vgpu_is_self_addr(real_fn) && GL_LOAD_FN(g_real_eglGetCurrentContext) == NULL) {
            GL_STORE_FN(g_real_eglGetCurrentContext, (pfn_eglGetCurrentContext)real_fn);
        }
        return NULL;
    }
    if (strcmp(symbol, "glXGetCurrentContext") == 0) {
        if (real_fn != NULL && !vgpu_is_self_addr(real_fn) && GL_LOAD_FN(g_real_glXGetCurrentContext) == NULL) {
            GL_STORE_FN(g_real_glXGetCurrentContext, (pfn_glXGetCurrentContext)real_fn);
        }
        return NULL;
    }
    if (strcmp(symbol, "eglCreateContext") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_eglCreateContext, pfn_eglCreateContext, beta9_eglCreateContext);
    }
    if (strcmp(symbol, "eglDestroyContext") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_eglDestroyContext, pfn_eglDestroyContext, beta9_eglDestroyContext);
    }
    if (strcmp(symbol, "glXCreateContext") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glXCreateContext, pfn_glXCreateContext, beta9_glXCreateContext);
    }
    if (strcmp(symbol, "glXCreateNewContext") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glXCreateNewContext, pfn_glXCreateNewContext, beta9_glXCreateNewContext);
    }
    if (strcmp(symbol, "glXCreateContextAttribsARB") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glXCreateContextAttribsARB, pfn_glXCreateContextAttribsARB, beta9_glXCreateContextAttribsARB);
    }
    if (strcmp(symbol, "glXDestroyContext") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glXDestroyContext, pfn_glXDestroyContext, beta9_glXDestroyContext);
    }
    if (strcmp(symbol, "glGetError") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glGetError, pfn_glGetError, beta9_glGetError);
    }
    if (strcmp(symbol, "glGetIntegerv") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glGetIntegerv, pfn_glGetIntegerv, beta9_glGetIntegerv);
    }
    if (strcmp(symbol, "glGetInteger64v") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glGetInteger64v, pfn_glGetInteger64v, beta9_glGetInteger64v);
    }
    if (strcmp(symbol, "glBufferData") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glBufferData, pfn_glBufferData, beta9_glBufferData);
    }
    if (strcmp(symbol, "glNamedBufferData") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glNamedBufferData, pfn_glNamedBufferData, beta9_glNamedBufferData);
    }
    if (strcmp(symbol, "glNamedBufferDataEXT") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glNamedBufferDataEXT, pfn_glNamedBufferData, beta9_glNamedBufferDataEXT);
    }
    if (strcmp(symbol, "glBufferStorage") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glBufferStorage, pfn_glBufferStorage, beta9_glBufferStorage);
    }
    if (strcmp(symbol, "glBufferStorageEXT") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glBufferStorageEXT, pfn_glBufferStorage, beta9_glBufferStorageEXT);
    }
    if (strcmp(symbol, "glNamedBufferStorage") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glNamedBufferStorage, pfn_glNamedBufferStorage, beta9_glNamedBufferStorage);
    }
    if (strcmp(symbol, "glNamedBufferStorageEXT") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glNamedBufferStorageEXT, pfn_glNamedBufferStorage, beta9_glNamedBufferStorageEXT);
    }
    if (strcmp(symbol, "glDeleteBuffers") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glDeleteBuffers, pfn_glDeleteBuffers, beta9_glDeleteBuffers);
    }
    if (strcmp(symbol, "glTexImage2D") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexImage2D, pfn_glTexImage2D, beta9_glTexImage2D);
    }
    if (strcmp(symbol, "glTexImage3D") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexImage3D, pfn_glTexImage3D, beta9_glTexImage3D);
    }
    if (strcmp(symbol, "glCopyTexImage2D") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glCopyTexImage2D, pfn_glCopyTexImage2D, beta9_glCopyTexImage2D);
    }
    if (strcmp(symbol, "glTexImage2DMultisample") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexImage2DMultisample, pfn_glTexImage2DMultisample, beta9_glTexImage2DMultisample);
    }
    if (strcmp(symbol, "glTexImage3DMultisample") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexImage3DMultisample, pfn_glTexImage3DMultisample, beta9_glTexImage3DMultisample);
    }
    if (strcmp(symbol, "glCompressedTexImage2D") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glCompressedTexImage2D, pfn_glCompressedTexImage2D, beta9_glCompressedTexImage2D);
    }
    if (strcmp(symbol, "glCompressedTexImage3D") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glCompressedTexImage3D, pfn_glCompressedTexImage3D, beta9_glCompressedTexImage3D);
    }
    if (strcmp(symbol, "glTexStorage2D") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexStorage2D, pfn_glTexStorage2D, beta9_glTexStorage2D);
    }
    if (strcmp(symbol, "glTexStorage2DEXT") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexStorage2DEXT, pfn_glTexStorage2D, beta9_glTexStorage2DEXT);
    }
    if (strcmp(symbol, "glTexStorage3D") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexStorage3D, pfn_glTexStorage3D, beta9_glTexStorage3D);
    }
    if (strcmp(symbol, "glTexStorage3DEXT") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexStorage3DEXT, pfn_glTexStorage3D, beta9_glTexStorage3DEXT);
    }
    if (strcmp(symbol, "glTexStorage2DMultisample") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexStorage2DMultisample, pfn_glTexStorage2DMultisample, beta9_glTexStorage2DMultisample);
    }
    if (strcmp(symbol, "glTexStorage3DMultisample") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexStorage3DMultisample, pfn_glTexStorage3DMultisample, beta9_glTexStorage3DMultisample);
    }
    if (strcmp(symbol, "glTextureStorage2D") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTextureStorage2D, pfn_glTextureStorage2D, beta9_glTextureStorage2D);
    }
    if (strcmp(symbol, "glTextureStorage3D") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTextureStorage3D, pfn_glTextureStorage3D, beta9_glTextureStorage3D);
    }
    if (strcmp(symbol, "glTextureStorage2DMultisample") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTextureStorage2DMultisample, pfn_glTextureStorage2DMultisample, beta9_glTextureStorage2DMultisample);
    }
    if (strcmp(symbol, "glTextureStorage3DMultisample") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTextureStorage3DMultisample, pfn_glTextureStorage3DMultisample, beta9_glTextureStorage3DMultisample);
    }
    if (strcmp(symbol, "glDeleteTextures") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glDeleteTextures, pfn_glDeleteTextures, beta9_glDeleteTextures);
    }
    if (strcmp(symbol, "glRenderbufferStorage") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glRenderbufferStorage, pfn_glRenderbufferStorage, beta9_glRenderbufferStorage);
    }
    if (strcmp(symbol, "glRenderbufferStorageMultisample") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glRenderbufferStorageMultisample, pfn_glRenderbufferStorageMultisample, beta9_glRenderbufferStorageMultisample);
    }
    if (strcmp(symbol, "glNamedRenderbufferStorage") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glNamedRenderbufferStorage, pfn_glNamedRenderbufferStorage, beta9_glNamedRenderbufferStorage);
    }
    if (strcmp(symbol, "glNamedRenderbufferStorageMultisample") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glNamedRenderbufferStorageMultisample, pfn_glNamedRenderbufferStorageMultisample, beta9_glNamedRenderbufferStorageMultisample);
    }
    if (strcmp(symbol, "glDeleteRenderbuffers") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glDeleteRenderbuffers, pfn_glDeleteRenderbuffers, beta9_glDeleteRenderbuffers);
    }
    if (strcmp(symbol, "glFlush") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glFlush, pfn_glFlush, beta9_glFlush);
    }
    if (strcmp(symbol, "glFinish") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glFinish, pfn_glFinish, beta9_glFinish);
    }
    if (strcmp(symbol, "glDispatchCompute") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glDispatchCompute, pfn_glDispatchCompute, beta9_glDispatchCompute);
    }
    if (strcmp(symbol, "glDispatchComputeIndirect") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glDispatchComputeIndirect, pfn_glDispatchComputeIndirect, beta9_glDispatchComputeIndirect);
    }
    if (strcmp(symbol, "eglSwapBuffers") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_eglSwapBuffers, pfn_eglSwapBuffers, beta9_eglSwapBuffers);
    }
    if (strcmp(symbol, "glXSwapBuffers") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glXSwapBuffers, pfn_glXSwapBuffers, beta9_glXSwapBuffers);
    }
    return NULL;
}
#undef SAVE_GL_REAL_AND_RETURN

static void *beta9_eglGetProcAddress(const char *procname) {
    vgpu_ensure_init();
    pfn_eglGetProcAddress fn = GL_LOAD_FN(g_real_eglGetProcAddress);
    if (fn == NULL) {
        fn = (pfn_eglGetProcAddress)vgpu_raw_dlsym(RTLD_NEXT, "eglGetProcAddress");
        if (fn != NULL) GL_STORE_FN(g_real_eglGetProcAddress, fn);
    }
    if (fn == NULL) return NULL;
    void *real_fn = fn(procname);
    if (real_fn != NULL && vgpu_is_enabled() && procname != NULL && t_gl_in_proc_addr == 0 &&
        strncmp(procname, "glX", 3) != 0) {
        void *hook = vgpu_lookup_gl_hook(procname, real_fn);
        if (hook != NULL) return hook;
    }
    return real_fn;
}

static void *beta9_glXGetProcAddress(const unsigned char *procName) {
    vgpu_ensure_init();
    pfn_glXGetProcAddress fn = GL_LOAD_FN(g_real_glXGetProcAddress);
    if (fn == NULL) {
        fn = (pfn_glXGetProcAddress)vgpu_raw_dlsym(RTLD_NEXT, "glXGetProcAddress");
        if (fn != NULL) GL_STORE_FN(g_real_glXGetProcAddress, fn);
    }
    if (fn == NULL) return NULL;
    void *real_fn = fn(procName);
    if (real_fn != NULL && vgpu_is_enabled() && procName != NULL && t_gl_in_proc_addr == 0 &&
        strncmp((const char *)procName, "egl", 3) != 0) {
        void *hook = vgpu_lookup_gl_hook((const char *)procName, real_fn);
        if (hook != NULL) return hook;
    }
    return real_fn;
}

static void *beta9_glXGetProcAddressARB(const unsigned char *procName) {
    vgpu_ensure_init();
    pfn_glXGetProcAddress fn = GL_LOAD_FN(g_real_glXGetProcAddressARB);
    if (fn == NULL) {
        fn = (pfn_glXGetProcAddress)vgpu_raw_dlsym(RTLD_NEXT, "glXGetProcAddressARB");
        if (fn == NULL) {
            fn = (pfn_glXGetProcAddress)vgpu_raw_dlsym(RTLD_NEXT, "glXGetProcAddress");
        }
        if (fn != NULL) GL_STORE_FN(g_real_glXGetProcAddressARB, fn);
    }
    if (fn == NULL) return NULL;
    void *real_fn = fn(procName);
    if (real_fn != NULL && vgpu_is_enabled() && procName != NULL && t_gl_in_proc_addr == 0 &&
        strncmp((const char *)procName, "egl", 3) != 0) {
        void *hook = vgpu_lookup_gl_hook((const char *)procName, real_fn);
        if (hook != NULL) return hook;
    }
    return real_fn;
}

/* -------------------------------------------------------------------------
 * Exported LD_PRELOAD entry points (thin wrappers to internal static hooks)
 * ------------------------------------------------------------------------- */

VGPU_API void *eglGetProcAddress(const char *procname) { return beta9_eglGetProcAddress(procname); }
VGPU_API void *glXGetProcAddress(const unsigned char *procName) { return beta9_glXGetProcAddress(procName); }
VGPU_API void *glXGetProcAddressARB(const unsigned char *procName) { return beta9_glXGetProcAddressARB(procName); }
VGPU_API EGLContext eglCreateContext(EGLDisplay dpy, EGLConfig config, EGLContext share_context, const int *attrib_list) {
    return beta9_eglCreateContext(dpy, config, share_context, attrib_list);
}
VGPU_API EGLBoolean eglDestroyContext(EGLDisplay dpy, EGLContext ctx) { return beta9_eglDestroyContext(dpy, ctx); }
VGPU_API GLXContext glXCreateContext(void *dpy, void *vis, GLXContext shareList, int direct) {
    return beta9_glXCreateContext(dpy, vis, shareList, direct);
}
VGPU_API GLXContext glXCreateNewContext(void *dpy, GLXFBConfig config, int render_type, GLXContext share_list, int direct) {
    return beta9_glXCreateNewContext(dpy, config, render_type, share_list, direct);
}
VGPU_API GLXContext glXCreateContextAttribsARB(void *dpy, GLXFBConfig config, GLXContext share_context, int direct, const int *attrib_list) {
    return beta9_glXCreateContextAttribsARB(dpy, config, share_context, direct, attrib_list);
}
VGPU_API void glXDestroyContext(void *dpy, GLXContext ctx) { beta9_glXDestroyContext(dpy, ctx); }
VGPU_API GLenum glGetError(void) { return beta9_glGetError(); }
VGPU_API void glGetIntegerv(GLenum pname, GLint *data) { beta9_glGetIntegerv(pname, data); }
VGPU_API void glGetInteger64v(GLenum pname, GLint64 *data) { beta9_glGetInteger64v(pname, data); }
VGPU_API void glBufferData(GLenum target, GLsizeiptr size, const void *data, GLenum usage) { beta9_glBufferData(target, size, data, usage); }
VGPU_API void glNamedBufferData(GLuint buffer, GLsizeiptr size, const void *data, GLenum usage) { beta9_glNamedBufferData(buffer, size, data, usage); }
VGPU_API void glNamedBufferDataEXT(GLuint buffer, GLsizeiptr size, const void *data, GLenum usage) { beta9_glNamedBufferDataEXT(buffer, size, data, usage); }
VGPU_API void glBufferStorage(GLenum target, GLsizeiptr size, const void *data, GLbitfield flags) { beta9_glBufferStorage(target, size, data, flags); }
VGPU_API void glBufferStorageEXT(GLenum target, GLsizeiptr size, const void *data, GLbitfield flags) { beta9_glBufferStorageEXT(target, size, data, flags); }
VGPU_API void glNamedBufferStorage(GLuint buffer, GLsizeiptr size, const void *data, GLbitfield flags) { beta9_glNamedBufferStorage(buffer, size, data, flags); }
VGPU_API void glNamedBufferStorageEXT(GLuint buffer, GLsizeiptr size, const void *data, GLbitfield flags) { beta9_glNamedBufferStorageEXT(buffer, size, data, flags); }
VGPU_API void glDeleteBuffers(GLsizei n, const GLuint *buffers) { beta9_glDeleteBuffers(n, buffers); }
VGPU_API void glTexImage2D(GLenum target, GLint level, GLint internalformat, GLsizei width, GLsizei height, GLint border, GLenum format, GLenum type, const void *pixels) {
    beta9_glTexImage2D(target, level, internalformat, width, height, border, format, type, pixels);
}
VGPU_API void glTexImage3D(GLenum target, GLint level, GLint internalformat, GLsizei width, GLsizei height, GLsizei depth, GLint border, GLenum format, GLenum type, const void *pixels) {
    beta9_glTexImage3D(target, level, internalformat, width, height, depth, border, format, type, pixels);
}
VGPU_API void glCopyTexImage2D(GLenum target, GLint level, GLenum internalformat, GLint x, GLint y, GLsizei width, GLsizei height, GLint border) {
    beta9_glCopyTexImage2D(target, level, internalformat, x, y, width, height, border);
}
VGPU_API void glTexImage2DMultisample(GLenum target, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height, GLboolean fixedsamplelocations) {
    beta9_glTexImage2DMultisample(target, samples, internalformat, width, height, fixedsamplelocations);
}
VGPU_API void glTexImage3DMultisample(GLenum target, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth, GLboolean fixedsamplelocations) {
    beta9_glTexImage3DMultisample(target, samples, internalformat, width, height, depth, fixedsamplelocations);
}
VGPU_API void glCompressedTexImage2D(GLenum target, GLint level, GLenum internalformat, GLsizei width, GLsizei height, GLint border, GLsizei imageSize, const void *data) {
    beta9_glCompressedTexImage2D(target, level, internalformat, width, height, border, imageSize, data);
}
VGPU_API void glCompressedTexImage3D(GLenum target, GLint level, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth, GLint border, GLsizei imageSize, const void *data) {
    beta9_glCompressedTexImage3D(target, level, internalformat, width, height, depth, border, imageSize, data);
}
VGPU_API void glTexStorage2D(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height) {
    beta9_glTexStorage2D(target, levels, internalformat, width, height);
}
VGPU_API void glTexStorage2DEXT(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height) {
    beta9_glTexStorage2DEXT(target, levels, internalformat, width, height);
}
VGPU_API void glTexStorage3D(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth) {
    beta9_glTexStorage3D(target, levels, internalformat, width, height, depth);
}
VGPU_API void glTexStorage3DEXT(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth) {
    beta9_glTexStorage3DEXT(target, levels, internalformat, width, height, depth);
}
VGPU_API void glTexStorage2DMultisample(GLenum target, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height, GLboolean fixedsamplelocations) {
    beta9_glTexStorage2DMultisample(target, samples, internalformat, width, height, fixedsamplelocations);
}
VGPU_API void glTexStorage3DMultisample(GLenum target, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth, GLboolean fixedsamplelocations) {
    beta9_glTexStorage3DMultisample(target, samples, internalformat, width, height, depth, fixedsamplelocations);
}
VGPU_API void glTextureStorage2D(GLuint texture, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height) {
    beta9_glTextureStorage2D(texture, levels, internalformat, width, height);
}
VGPU_API void glTextureStorage3D(GLuint texture, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth) {
    beta9_glTextureStorage3D(texture, levels, internalformat, width, height, depth);
}
VGPU_API void glTextureStorage2DMultisample(GLuint texture, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height, GLboolean fixedsamplelocations) {
    beta9_glTextureStorage2DMultisample(texture, samples, internalformat, width, height, fixedsamplelocations);
}
VGPU_API void glTextureStorage3DMultisample(GLuint texture, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth, GLboolean fixedsamplelocations) {
    beta9_glTextureStorage3DMultisample(texture, samples, internalformat, width, height, depth, fixedsamplelocations);
}
VGPU_API void glDeleteTextures(GLsizei n, const GLuint *textures) { beta9_glDeleteTextures(n, textures); }
VGPU_API void glRenderbufferStorage(GLenum target, GLenum internalformat, GLsizei width, GLsizei height) {
    beta9_glRenderbufferStorage(target, internalformat, width, height);
}
VGPU_API void glRenderbufferStorageMultisample(GLenum target, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height) {
    beta9_glRenderbufferStorageMultisample(target, samples, internalformat, width, height);
}
VGPU_API void glNamedRenderbufferStorage(GLuint renderbuffer, GLenum internalformat, GLsizei width, GLsizei height) {
    beta9_glNamedRenderbufferStorage(renderbuffer, internalformat, width, height);
}
VGPU_API void glNamedRenderbufferStorageMultisample(GLuint renderbuffer, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height) {
    beta9_glNamedRenderbufferStorageMultisample(renderbuffer, samples, internalformat, width, height);
}
VGPU_API void glDeleteRenderbuffers(GLsizei n, const GLuint *renderbuffers) { beta9_glDeleteRenderbuffers(n, renderbuffers); }
VGPU_API void glFlush(void) { beta9_glFlush(); }
VGPU_API void glFinish(void) { beta9_glFinish(); }
VGPU_API void glDispatchCompute(GLuint num_groups_x, GLuint num_groups_y, GLuint num_groups_z) {
    beta9_glDispatchCompute(num_groups_x, num_groups_y, num_groups_z);
}
VGPU_API void glDispatchComputeIndirect(ptrdiff_t indirect) { beta9_glDispatchComputeIndirect(indirect); }
VGPU_API EGLBoolean eglSwapBuffers(EGLDisplay dpy, EGLSurface surface) { return beta9_eglSwapBuffers(dpy, surface); }
VGPU_API void glXSwapBuffers(void *dpy, GLXDrawable drawable) { beta9_glXSwapBuffers(dpy, drawable); }

/*
 * vgpu_gl.c - OpenGL, OpenGL ES, EGL, and GLX VRAM + render/compute isolation.
 *
 * Intercepts GLVND / NVIDIA OpenGL, GLES, EGL, and GLX calls via LD_PRELOAD,
 * dlsym, eglGetProcAddress, and glXGetProcAddress(ARB):
 *   - Enforces container-wide VRAM quota on buffers, textures, and renderbuffers
 *     (reporting spec-compliant GL_OUT_OF_MEMORY via glGetError).
 *   - Virtualizes GL_NVX_gpu_memory_info queries (dedicated / total / current free KB).
 *   - Applies smooth duty-cycle render & compute throttling at SwapBuffers / Flush /
 *     Finish / DispatchCompute boundaries.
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
typedef void *EGLSurface;
typedef unsigned int EGLBoolean;
typedef void *GLXDrawable;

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
#define GL_TEXTURE_BINDING_BUFFER                      0x8C2CU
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

/* Renderbuffer binding */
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

/* Function pointer types */
typedef void *(*pfn_eglGetProcAddress)(const char *);
typedef void *(*pfn_glXGetProcAddress)(const unsigned char *);
typedef GLenum (*pfn_glGetError)(void);
typedef void (*pfn_glGetIntegerv)(GLenum, GLint *);
typedef void (*pfn_glGetInteger64v)(GLenum, GLint64 *);
typedef void (*pfn_glBufferData)(GLenum, GLsizeiptr, const void *, GLenum);
typedef void (*pfn_glNamedBufferData)(GLuint, GLsizeiptr, const void *, GLenum);
typedef void (*pfn_glBufferStorage)(GLenum, GLsizeiptr, const void *, GLbitfield);
typedef void (*pfn_glNamedBufferStorage)(GLuint, GLsizeiptr, const void *, GLbitfield);
typedef void (*pfn_glDeleteBuffers)(GLsizei, const GLuint *);
typedef void (*pfn_glTexImage2D)(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *);
typedef void (*pfn_glTexImage3D)(GLenum, GLint, GLint, GLsizei, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *);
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

static pthread_mutex_t g_gl_resolve_lock = PTHREAD_MUTEX_INITIALIZER;
static __thread bool t_gl_oom_error = false;
static __thread int t_gl_in_proc_addr = 0;

static pfn_eglGetProcAddress g_real_eglGetProcAddress = NULL;
static pfn_glXGetProcAddress g_real_glXGetProcAddress = NULL;
static pfn_glXGetProcAddress g_real_glXGetProcAddressARB = NULL;
static pfn_glGetError g_real_glGetError = NULL;
static pfn_glGetIntegerv g_real_glGetIntegerv = NULL;
static pfn_glGetInteger64v g_real_glGetInteger64v = NULL;
static pfn_glBufferData g_real_glBufferData = NULL;
static pfn_glNamedBufferData g_real_glNamedBufferData = NULL;
static pfn_glNamedBufferData g_real_glNamedBufferDataEXT = NULL;
static pfn_glBufferStorage g_real_glBufferStorage = NULL;
static pfn_glNamedBufferStorage g_real_glNamedBufferStorage = NULL;
static pfn_glNamedBufferStorage g_real_glNamedBufferStorageEXT = NULL;
static pfn_glDeleteBuffers g_real_glDeleteBuffers = NULL;
static pfn_glTexImage2D g_real_glTexImage2D = NULL;
static pfn_glTexImage3D g_real_glTexImage3D = NULL;
static pfn_glTexImage2DMultisample g_real_glTexImage2DMultisample = NULL;
static pfn_glTexImage3DMultisample g_real_glTexImage3DMultisample = NULL;
static pfn_glCompressedTexImage2D g_real_glCompressedTexImage2D = NULL;
static pfn_glCompressedTexImage3D g_real_glCompressedTexImage3D = NULL;
static pfn_glTexStorage2D g_real_glTexStorage2D = NULL;
static pfn_glTexStorage3D g_real_glTexStorage3D = NULL;
static pfn_glTexStorage2DMultisample g_real_glTexStorage2DMultisample = NULL;
static pfn_glTexStorage3DMultisample g_real_glTexStorage3DMultisample = NULL;
static pfn_glTextureStorage2D g_real_glTextureStorage2D = NULL;
static pfn_glTextureStorage3D g_real_glTextureStorage3D = NULL;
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

void vgpu_gl_after_fork(void) {
    pthread_mutex_init(&g_gl_resolve_lock, NULL);
    t_gl_oom_error = false;
    t_gl_in_proc_addr = 0;
}

static void *resolve_gl_symbol(const char *name) {
    void *sym = vgpu_raw_dlsym(RTLD_NEXT, name);
    if (sym != NULL) {
        return sym;
    }
    if (g_real_eglGetProcAddress == NULL) {
        g_real_eglGetProcAddress = (pfn_eglGetProcAddress)vgpu_raw_dlsym(RTLD_NEXT, "eglGetProcAddress");
    }
    if (g_real_eglGetProcAddress != NULL && t_gl_in_proc_addr == 0) {
        t_gl_in_proc_addr++;
        sym = g_real_eglGetProcAddress(name);
        t_gl_in_proc_addr--;
        if (sym != NULL) {
            return sym;
        }
    }
    if (g_real_glXGetProcAddress == NULL) {
        g_real_glXGetProcAddress = (pfn_glXGetProcAddress)vgpu_raw_dlsym(RTLD_NEXT, "glXGetProcAddress");
    }
    if (g_real_glXGetProcAddress != NULL && t_gl_in_proc_addr == 0) {
        t_gl_in_proc_addr++;
        sym = g_real_glXGetProcAddress((const unsigned char *)name);
        t_gl_in_proc_addr--;
        if (sym != NULL) {
            return sym;
        }
    }
    if (g_real_glXGetProcAddressARB == NULL) {
        g_real_glXGetProcAddressARB = (pfn_glXGetProcAddress)vgpu_raw_dlsym(RTLD_NEXT, "glXGetProcAddressARB");
    }
    if (g_real_glXGetProcAddressARB != NULL && t_gl_in_proc_addr == 0) {
        t_gl_in_proc_addr++;
        sym = g_real_glXGetProcAddressARB((const unsigned char *)name);
        t_gl_in_proc_addr--;
        if (sym != NULL) {
            return sym;
        }
    }
    return NULL;
}

#define ENSURE_GL_REAL(field, type, name, hook_fn)              \
    do {                                                        \
        if ((field) == NULL) {                                  \
            void *p__ = resolve_gl_symbol(name);                \
            if (p__ != NULL && p__ != (void *)(hook_fn)) {      \
                (field) = (type)p__;                            \
            }                                                   \
        }                                                       \
    } while (0)

static GLuint gl_bound_object(GLenum binding_enum);
void glGetIntegerv(GLenum pname, GLint *data);
void glFinish(void);

static GLuint gl_bound_object(GLenum binding_enum) {
    if (binding_enum == 0) {
        return 0;
    }
    if (g_real_glGetIntegerv == NULL) {
        void *p = resolve_gl_symbol("glGetIntegerv");
        if (p != NULL && p != (void *)glGetIntegerv) {
            g_real_glGetIntegerv = (pfn_glGetIntegerv)p;
        }
    }
    if (g_real_glGetIntegerv == NULL) {
        return 0;
    }
    GLint id = 0;
    g_real_glGetIntegerv(binding_enum, &id);
    return (id > 0) ? (GLuint)id : 0;
}

static GLenum buffer_binding_for_target(GLenum target) {
    switch (target) {
        case GL_ARRAY_BUFFER:              return GL_ARRAY_BUFFER_BINDING;
        case GL_ELEMENT_ARRAY_BUFFER:      return GL_ELEMENT_ARRAY_BUFFER_BINDING;
        case GL_PIXEL_PACK_BUFFER:         return GL_PIXEL_PACK_BUFFER_BINDING;
        case GL_PIXEL_UNPACK_BUFFER:       return GL_PIXEL_UNPACK_BUFFER_BINDING;
        case GL_UNIFORM_BUFFER:            return GL_UNIFORM_BUFFER_BINDING;
        case GL_TEXTURE_BUFFER:            return GL_TEXTURE_BINDING_BUFFER;
        case GL_TRANSFORM_FEEDBACK_BUFFER: return GL_TRANSFORM_FEEDBACK_BUFFER_BINDING;
        case GL_COPY_READ_BUFFER:          return GL_COPY_READ_BUFFER;
        case GL_COPY_WRITE_BUFFER:         return GL_COPY_WRITE_BUFFER;
        case GL_DRAW_INDIRECT_BUFFER:      return GL_DRAW_INDIRECT_BUFFER_BINDING;
        case GL_SHADER_STORAGE_BUFFER:     return GL_SHADER_STORAGE_BUFFER_BINDING;
        case GL_DISPATCH_INDIRECT_BUFFER:  return GL_DISPATCH_INDIRECT_BUFFER_BINDING;
        case GL_ATOMIC_COUNTER_BUFFER:     return GL_ATOMIC_COUNTER_BUFFER_BINDING;
        default:                           return 0;
    }
}

static GLenum texture_binding_for_target(GLenum target) {
    switch (target) {
        case GL_TEXTURE_2D:                   return GL_TEXTURE_BINDING_2D;
        case GL_TEXTURE_3D:                   return GL_TEXTURE_BINDING_3D;
        case GL_TEXTURE_RECTANGLE:            return GL_TEXTURE_BINDING_RECTANGLE;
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

static uint64_t gl_bytes_per_pixel(GLenum internalformat, GLenum format, GLenum type) {
    switch (internalformat) {
        case GL_R8: case GL_R8I: case GL_R8UI:
            return 1;
        case GL_R16: case GL_R16F: case GL_R16I: case GL_R16UI:
        case GL_RG8: case GL_RG8I: case GL_RG8UI:
        case GL_RGBA4: case GL_RGB5_A1: case GL_RGB565:
        case GL_DEPTH_COMPONENT16:
            return 2;
        case GL_RGB8: case GL_SRGB8: case GL_RGB8I: case GL_RGB8UI:
            return 4; /* Hardware pads 24-bit RGB to 32-bit in VRAM */
        case GL_R32F: case GL_R32I: case GL_R32UI:
        case GL_RG16: case GL_RG16F: case GL_RG16I: case GL_RG16UI:
        case GL_RGBA8: case GL_SRGB8_ALPHA8: case GL_RGBA8I: case GL_RGBA8UI:
        case GL_RGB10_A2: case GL_R11F_G11F_B10F: case GL_RGB9_E5:
        case GL_DEPTH_COMPONENT24: case GL_DEPTH_COMPONENT32: case GL_DEPTH_COMPONENT32F:
        case GL_DEPTH24_STENCIL8:
            return 4;
        case GL_RG32F: case GL_RG32I: case GL_RG32UI:
        case GL_RGB16: case GL_RGB16F: case GL_RGB16I: case GL_RGB16UI:
        case GL_RGBA16: case GL_RGBA16F: case GL_RGBA16I: case GL_RGBA16UI:
        case GL_DEPTH32F_STENCIL8:
            return 8;
        case GL_RGB32F: case GL_RGB32I: case GL_RGB32UI:
        case GL_RGBA32F: case GL_RGBA32I: case GL_RGBA32UI:
            return 16;
        default:
            break;
    }

    uint64_t comps = 4;
    switch (format) {
        case GL_RED: case GL_ALPHA: case GL_LUMINANCE: case GL_DEPTH_COMPONENT:
            comps = 1; break;
        case GL_RG: case GL_LUMINANCE_ALPHA: case GL_DEPTH_STENCIL:
            comps = 2; break;
        case GL_RGB: case GL_BGR:
            comps = 4; break; /* Padded to 4 channels on GPU */
        case GL_RGBA: case GL_BGRA:
            comps = 4; break;
        default:
            comps = 4; break;
    }
    uint64_t comp_size = 1;
    switch (type) {
        case GL_BYTE: case GL_UNSIGNED_BYTE:
            comp_size = 1; break;
        case GL_SHORT: case GL_UNSIGNED_SHORT: case GL_HALF_FLOAT:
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
    uint64_t bpp = gl_bytes_per_pixel(internalformat, 0, 0);
    uint64_t mult = (samples > 1) ? (uint64_t)samples : 1ULL;
    uint64_t faces = (target == GL_TEXTURE_CUBE_MAP) ? 6ULL : 1ULL;
    uint64_t total = 0;
    uint64_t w = (uint64_t)width;
    uint64_t h = (uint64_t)height;
    uint64_t d = (uint64_t)depth;
    bool shrink_depth = (target == GL_TEXTURE_3D);

    for (GLsizei lvl = 0; lvl < levels; lvl++) {
        total += w * h * d * bpp * mult * faces;
        if (w > 1) w >>= 1;
        if (h > 1) h >>= 1;
        if (shrink_depth && d > 1) d >>= 1;
    }
    return total;
}

static inline uint64_t gl_tex_key(GLuint tex_id, uint32_t sub_key) {
    return ((uint64_t)tex_id << 16) | (uint64_t)(sub_key & 0xFFFFU);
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
    ENSURE_GL_REAL(g_real_glFinish, pfn_glFinish, "glFinish", glFinish);
    if (g_real_glFinish == NULL) {
        return;
    }
    uint64_t t0 = vgpu_monotonic_ns();
    g_real_glFinish();
    uint64_t t1 = vgpu_monotonic_ns();
    if (t1 > t0) {
        vgpu_throttle_account_busy(t1 - t0, VGPU_GFX_MAX_SLEEP_NS);
    }
}

/* -------------------------------------------------------------------------
 * OpenGL / GLES / EGL / GLX interceptors
 * ------------------------------------------------------------------------- */

GLenum glGetError(void) {
    vgpu_ensure_init();
    if (t_gl_oom_error) {
        t_gl_oom_error = false;
        return GL_OUT_OF_MEMORY;
    }
    ENSURE_GL_REAL(g_real_glGetError, pfn_glGetError, "glGetError", glGetError);
    if (g_real_glGetError == NULL) {
        return GL_NO_ERROR;
    }
    return g_real_glGetError();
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

void glGetIntegerv(GLenum pname, GLint *data) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glGetIntegerv, pfn_glGetIntegerv, "glGetIntegerv", glGetIntegerv);
    if (g_real_glGetIntegerv == NULL) {
        return;
    }
    g_real_glGetIntegerv(pname, data);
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

void glGetInteger64v(GLenum pname, GLint64 *data) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glGetInteger64v, pfn_glGetInteger64v, "glGetInteger64v", glGetInteger64v);
    if (g_real_glGetInteger64v == NULL) {
        return;
    }
    g_real_glGetInteger64v(pname, data);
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

void glBufferData(GLenum target, GLsizeiptr size, const void *data, GLenum usage) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glBufferData, pfn_glBufferData, "glBufferData", glBufferData);
    if (g_real_glBufferData == NULL) {
        return;
    }
    if (vgpu_is_enabled() && size >= 0) {
        GLuint buf = gl_bound_object(buffer_binding_for_target(target));
        if (buf != 0 && !vgpu_update_allocation((uint64_t)buf, 0, (uint64_t)size, VGPU_KIND_GL_BUFFER)) {
            t_gl_oom_error = true;
            return;
        }
    }
    g_real_glBufferData(target, size, data, usage);
}

void glNamedBufferData(GLuint buffer, GLsizeiptr size, const void *data, GLenum usage) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glNamedBufferData, pfn_glNamedBufferData, "glNamedBufferData", glNamedBufferData);
    if (g_real_glNamedBufferData == NULL) {
        return;
    }
    if (vgpu_is_enabled() && buffer != 0 && size >= 0) {
        if (!vgpu_update_allocation((uint64_t)buffer, 0, (uint64_t)size, VGPU_KIND_GL_BUFFER)) {
            t_gl_oom_error = true;
            return;
        }
    }
    g_real_glNamedBufferData(buffer, size, data, usage);
}

void glNamedBufferDataEXT(GLuint buffer, GLsizeiptr size, const void *data, GLenum usage) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glNamedBufferDataEXT, pfn_glNamedBufferData, "glNamedBufferDataEXT", glNamedBufferDataEXT);
    if (g_real_glNamedBufferDataEXT == NULL) {
        return;
    }
    if (vgpu_is_enabled() && buffer != 0 && size >= 0) {
        if (!vgpu_update_allocation((uint64_t)buffer, 0, (uint64_t)size, VGPU_KIND_GL_BUFFER)) {
            t_gl_oom_error = true;
            return;
        }
    }
    g_real_glNamedBufferDataEXT(buffer, size, data, usage);
}

void glBufferStorage(GLenum target, GLsizeiptr size, const void *data, GLbitfield flags) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glBufferStorage, pfn_glBufferStorage, "glBufferStorage", glBufferStorage);
    if (g_real_glBufferStorage == NULL) {
        return;
    }
    if (vgpu_is_enabled() && size >= 0) {
        GLuint buf = gl_bound_object(buffer_binding_for_target(target));
        if (buf != 0 && !vgpu_update_allocation((uint64_t)buf, 0, (uint64_t)size, VGPU_KIND_GL_BUFFER)) {
            t_gl_oom_error = true;
            return;
        }
    }
    g_real_glBufferStorage(target, size, data, flags);
}

void glNamedBufferStorage(GLuint buffer, GLsizeiptr size, const void *data, GLbitfield flags) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glNamedBufferStorage, pfn_glNamedBufferStorage, "glNamedBufferStorage", glNamedBufferStorage);
    if (g_real_glNamedBufferStorage == NULL) {
        return;
    }
    if (vgpu_is_enabled() && buffer != 0 && size >= 0) {
        if (!vgpu_update_allocation((uint64_t)buffer, 0, (uint64_t)size, VGPU_KIND_GL_BUFFER)) {
            t_gl_oom_error = true;
            return;
        }
    }
    g_real_glNamedBufferStorage(buffer, size, data, flags);
}

void glNamedBufferStorageEXT(GLuint buffer, GLsizeiptr size, const void *data, GLbitfield flags) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glNamedBufferStorageEXT, pfn_glNamedBufferStorage, "glNamedBufferStorageEXT", glNamedBufferStorageEXT);
    if (g_real_glNamedBufferStorageEXT == NULL) {
        return;
    }
    if (vgpu_is_enabled() && buffer != 0 && size >= 0) {
        if (!vgpu_update_allocation((uint64_t)buffer, 0, (uint64_t)size, VGPU_KIND_GL_BUFFER)) {
            t_gl_oom_error = true;
            return;
        }
    }
    g_real_glNamedBufferStorageEXT(buffer, size, data, flags);
}

void glDeleteBuffers(GLsizei n, const GLuint *buffers) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glDeleteBuffers, pfn_glDeleteBuffers, "glDeleteBuffers", glDeleteBuffers);
    if (g_real_glDeleteBuffers != NULL) {
        g_real_glDeleteBuffers(n, buffers);
    }
    if (vgpu_is_enabled() && buffers != NULL && n > 0) {
        for (GLsizei i = 0; i < n; i++) {
            if (buffers[i] != 0) {
                vgpu_release_allocation((uint64_t)buffers[i], VGPU_KIND_GL_BUFFER);
            }
        }
    }
}

/* Texture allocations */

void glTexImage2D(GLenum target, GLint level, GLint internalformat, GLsizei width, GLsizei height,
                  GLint border, GLenum format, GLenum type, const void *pixels) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glTexImage2D, pfn_glTexImage2D, "glTexImage2D", glTexImage2D);
    if (g_real_glTexImage2D == NULL) {
        return;
    }
    if (vgpu_is_enabled() && width >= 0 && height >= 0) {
        GLuint tex = gl_bound_object(texture_binding_for_target(target));
        if (tex != 0) {
            uint64_t bytes = (uint64_t)width * (uint64_t)height * gl_bytes_per_pixel((GLenum)internalformat, format, type);
            uint64_t key = gl_tex_key(tex, gl_tex_sub_key(target, level));
            if (!vgpu_update_allocation(key, (uint64_t)tex, bytes, VGPU_KIND_GL_TEXTURE)) {
                t_gl_oom_error = true;
                return;
            }
        }
    }
    g_real_glTexImage2D(target, level, internalformat, width, height, border, format, type, pixels);
}

void glTexImage3D(GLenum target, GLint level, GLint internalformat, GLsizei width, GLsizei height,
                  GLsizei depth, GLint border, GLenum format, GLenum type, const void *pixels) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glTexImage3D, pfn_glTexImage3D, "glTexImage3D", glTexImage3D);
    if (g_real_glTexImage3D == NULL) {
        return;
    }
    if (vgpu_is_enabled() && width >= 0 && height >= 0 && depth >= 0) {
        GLuint tex = gl_bound_object(texture_binding_for_target(target));
        if (tex != 0) {
            uint64_t bytes = (uint64_t)width * (uint64_t)height * (uint64_t)depth *
                             gl_bytes_per_pixel((GLenum)internalformat, format, type);
            uint64_t key = gl_tex_key(tex, gl_tex_sub_key(target, level));
            if (!vgpu_update_allocation(key, (uint64_t)tex, bytes, VGPU_KIND_GL_TEXTURE)) {
                t_gl_oom_error = true;
                return;
            }
        }
    }
    g_real_glTexImage3D(target, level, internalformat, width, height, depth, border, format, type, pixels);
}

void glTexImage2DMultisample(GLenum target, GLsizei samples, GLenum internalformat,
                             GLsizei width, GLsizei height, GLboolean fixedsamplelocations) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glTexImage2DMultisample, pfn_glTexImage2DMultisample, "glTexImage2DMultisample", glTexImage2DMultisample);
    if (g_real_glTexImage2DMultisample == NULL) {
        return;
    }
    if (vgpu_is_enabled() && width >= 0 && height >= 0) {
        GLuint tex = gl_bound_object(texture_binding_for_target(target));
        if (tex != 0) {
            uint64_t bytes = gl_texture_storage_bytes(target, 1, internalformat, width, height, 1, samples);
            uint64_t key = gl_tex_key(tex, 0xFFFEU);
            if (!vgpu_update_allocation(key, (uint64_t)tex, bytes, VGPU_KIND_GL_TEXTURE)) {
                t_gl_oom_error = true;
                return;
            }
        }
    }
    g_real_glTexImage2DMultisample(target, samples, internalformat, width, height, fixedsamplelocations);
}

void glTexImage3DMultisample(GLenum target, GLsizei samples, GLenum internalformat,
                             GLsizei width, GLsizei height, GLsizei depth, GLboolean fixedsamplelocations) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glTexImage3DMultisample, pfn_glTexImage3DMultisample, "glTexImage3DMultisample", glTexImage3DMultisample);
    if (g_real_glTexImage3DMultisample == NULL) {
        return;
    }
    if (vgpu_is_enabled() && width >= 0 && height >= 0 && depth >= 0) {
        GLuint tex = gl_bound_object(texture_binding_for_target(target));
        if (tex != 0) {
            uint64_t bytes = gl_texture_storage_bytes(target, 1, internalformat, width, height, depth, samples);
            uint64_t key = gl_tex_key(tex, 0xFFFEU);
            if (!vgpu_update_allocation(key, (uint64_t)tex, bytes, VGPU_KIND_GL_TEXTURE)) {
                t_gl_oom_error = true;
                return;
            }
        }
    }
    g_real_glTexImage3DMultisample(target, samples, internalformat, width, height, depth, fixedsamplelocations);
}

void glCompressedTexImage2D(GLenum target, GLint level, GLenum internalformat, GLsizei width,
                            GLsizei height, GLint border, GLsizei imageSize, const void *data) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glCompressedTexImage2D, pfn_glCompressedTexImage2D, "glCompressedTexImage2D", glCompressedTexImage2D);
    if (g_real_glCompressedTexImage2D == NULL) {
        return;
    }
    if (vgpu_is_enabled() && imageSize >= 0) {
        GLuint tex = gl_bound_object(texture_binding_for_target(target));
        if (tex != 0) {
            uint64_t key = gl_tex_key(tex, gl_tex_sub_key(target, level));
            if (!vgpu_update_allocation(key, (uint64_t)tex, (uint64_t)imageSize, VGPU_KIND_GL_TEXTURE)) {
                t_gl_oom_error = true;
                return;
            }
        }
    }
    g_real_glCompressedTexImage2D(target, level, internalformat, width, height, border, imageSize, data);
}

void glCompressedTexImage3D(GLenum target, GLint level, GLenum internalformat, GLsizei width,
                            GLsizei height, GLsizei depth, GLint border, GLsizei imageSize, const void *data) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glCompressedTexImage3D, pfn_glCompressedTexImage3D, "glCompressedTexImage3D", glCompressedTexImage3D);
    if (g_real_glCompressedTexImage3D == NULL) {
        return;
    }
    if (vgpu_is_enabled() && imageSize >= 0) {
        GLuint tex = gl_bound_object(texture_binding_for_target(target));
        if (tex != 0) {
            uint64_t key = gl_tex_key(tex, gl_tex_sub_key(target, level));
            if (!vgpu_update_allocation(key, (uint64_t)tex, (uint64_t)imageSize, VGPU_KIND_GL_TEXTURE)) {
                t_gl_oom_error = true;
                return;
            }
        }
    }
    g_real_glCompressedTexImage3D(target, level, internalformat, width, height, depth, border, imageSize, data);
}

void glTexStorage2D(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glTexStorage2D, pfn_glTexStorage2D, "glTexStorage2D", glTexStorage2D);
    if (g_real_glTexStorage2D == NULL) {
        return;
    }
    if (vgpu_is_enabled()) {
        GLuint tex = gl_bound_object(texture_binding_for_target(target));
        if (tex != 0) {
            uint64_t bytes = gl_texture_storage_bytes(target, levels, internalformat, width, height, 1, 1);
            uint64_t key = gl_tex_key(tex, 0xFFFFU);
            if (!vgpu_update_allocation(key, (uint64_t)tex, bytes, VGPU_KIND_GL_TEXTURE)) {
                t_gl_oom_error = true;
                return;
            }
        }
    }
    g_real_glTexStorage2D(target, levels, internalformat, width, height);
}

void glTexStorage3D(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glTexStorage3D, pfn_glTexStorage3D, "glTexStorage3D", glTexStorage3D);
    if (g_real_glTexStorage3D == NULL) {
        return;
    }
    if (vgpu_is_enabled()) {
        GLuint tex = gl_bound_object(texture_binding_for_target(target));
        if (tex != 0) {
            uint64_t bytes = gl_texture_storage_bytes(target, levels, internalformat, width, height, depth, 1);
            uint64_t key = gl_tex_key(tex, 0xFFFFU);
            if (!vgpu_update_allocation(key, (uint64_t)tex, bytes, VGPU_KIND_GL_TEXTURE)) {
                t_gl_oom_error = true;
                return;
            }
        }
    }
    g_real_glTexStorage3D(target, levels, internalformat, width, height, depth);
}

void glTexStorage2DMultisample(GLenum target, GLsizei samples, GLenum internalformat,
                               GLsizei width, GLsizei height, GLboolean fixedsamplelocations) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glTexStorage2DMultisample, pfn_glTexStorage2DMultisample, "glTexStorage2DMultisample", glTexStorage2DMultisample);
    if (g_real_glTexStorage2DMultisample == NULL) {
        return;
    }
    if (vgpu_is_enabled()) {
        GLuint tex = gl_bound_object(texture_binding_for_target(target));
        if (tex != 0) {
            uint64_t bytes = gl_texture_storage_bytes(target, 1, internalformat, width, height, 1, samples);
            uint64_t key = gl_tex_key(tex, 0xFFFFU);
            if (!vgpu_update_allocation(key, (uint64_t)tex, bytes, VGPU_KIND_GL_TEXTURE)) {
                t_gl_oom_error = true;
                return;
            }
        }
    }
    g_real_glTexStorage2DMultisample(target, samples, internalformat, width, height, fixedsamplelocations);
}

void glTexStorage3DMultisample(GLenum target, GLsizei samples, GLenum internalformat,
                               GLsizei width, GLsizei height, GLsizei depth, GLboolean fixedsamplelocations) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glTexStorage3DMultisample, pfn_glTexStorage3DMultisample, "glTexStorage3DMultisample", glTexStorage3DMultisample);
    if (g_real_glTexStorage3DMultisample == NULL) {
        return;
    }
    if (vgpu_is_enabled()) {
        GLuint tex = gl_bound_object(texture_binding_for_target(target));
        if (tex != 0) {
            uint64_t bytes = gl_texture_storage_bytes(target, 1, internalformat, width, height, depth, samples);
            uint64_t key = gl_tex_key(tex, 0xFFFFU);
            if (!vgpu_update_allocation(key, (uint64_t)tex, bytes, VGPU_KIND_GL_TEXTURE)) {
                t_gl_oom_error = true;
                return;
            }
        }
    }
    g_real_glTexStorage3DMultisample(target, samples, internalformat, width, height, depth, fixedsamplelocations);
}

void glTextureStorage2D(GLuint texture, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glTextureStorage2D, pfn_glTextureStorage2D, "glTextureStorage2D", glTextureStorage2D);
    if (g_real_glTextureStorage2D == NULL) {
        return;
    }
    if (vgpu_is_enabled() && texture != 0) {
        uint64_t bytes = gl_texture_storage_bytes(GL_TEXTURE_2D, levels, internalformat, width, height, 1, 1);
        uint64_t key = gl_tex_key(texture, 0xFFFFU);
        if (!vgpu_update_allocation(key, (uint64_t)texture, bytes, VGPU_KIND_GL_TEXTURE)) {
            t_gl_oom_error = true;
            return;
        }
    }
    g_real_glTextureStorage2D(texture, levels, internalformat, width, height);
}

void glTextureStorage3D(GLuint texture, GLsizei levels, GLenum internalformat,
                        GLsizei width, GLsizei height, GLsizei depth) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glTextureStorage3D, pfn_glTextureStorage3D, "glTextureStorage3D", glTextureStorage3D);
    if (g_real_glTextureStorage3D == NULL) {
        return;
    }
    if (vgpu_is_enabled() && texture != 0) {
        uint64_t bytes = gl_texture_storage_bytes(GL_TEXTURE_3D, levels, internalformat, width, height, depth, 1);
        uint64_t key = gl_tex_key(texture, 0xFFFFU);
        if (!vgpu_update_allocation(key, (uint64_t)texture, bytes, VGPU_KIND_GL_TEXTURE)) {
            t_gl_oom_error = true;
            return;
        }
    }
    g_real_glTextureStorage3D(texture, levels, internalformat, width, height, depth);
}

void glDeleteTextures(GLsizei n, const GLuint *textures) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glDeleteTextures, pfn_glDeleteTextures, "glDeleteTextures", glDeleteTextures);
    if (g_real_glDeleteTextures != NULL) {
        g_real_glDeleteTextures(n, textures);
    }
    if (vgpu_is_enabled() && textures != NULL && n > 0) {
        for (GLsizei i = 0; i < n; i++) {
            if (textures[i] != 0) {
                vgpu_release_by_owner((uint64_t)textures[i], VGPU_KIND_GL_TEXTURE);
            }
        }
    }
}

/* Renderbuffer allocations */

void glRenderbufferStorage(GLenum target, GLenum internalformat, GLsizei width, GLsizei height) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glRenderbufferStorage, pfn_glRenderbufferStorage, "glRenderbufferStorage", glRenderbufferStorage);
    if (g_real_glRenderbufferStorage == NULL) {
        return;
    }
    if (vgpu_is_enabled() && width >= 0 && height >= 0) {
        GLuint rb = gl_bound_object(GL_RENDERBUFFER_BINDING);
        if (rb != 0) {
            uint64_t bytes = (uint64_t)width * (uint64_t)height * gl_bytes_per_pixel(internalformat, 0, 0);
            if (!vgpu_update_allocation((uint64_t)rb, 0, bytes, VGPU_KIND_GL_RENDERBUFFER)) {
                t_gl_oom_error = true;
                return;
            }
        }
    }
    g_real_glRenderbufferStorage(target, internalformat, width, height);
}

void glRenderbufferStorageMultisample(GLenum target, GLsizei samples, GLenum internalformat,
                                      GLsizei width, GLsizei height) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glRenderbufferStorageMultisample, pfn_glRenderbufferStorageMultisample, "glRenderbufferStorageMultisample", glRenderbufferStorageMultisample);
    if (g_real_glRenderbufferStorageMultisample == NULL) {
        return;
    }
    if (vgpu_is_enabled() && width >= 0 && height >= 0) {
        GLuint rb = gl_bound_object(GL_RENDERBUFFER_BINDING);
        if (rb != 0) {
            uint64_t mult = (samples > 1) ? (uint64_t)samples : 1ULL;
            uint64_t bytes = (uint64_t)width * (uint64_t)height * mult * gl_bytes_per_pixel(internalformat, 0, 0);
            if (!vgpu_update_allocation((uint64_t)rb, 0, bytes, VGPU_KIND_GL_RENDERBUFFER)) {
                t_gl_oom_error = true;
                return;
            }
        }
    }
    g_real_glRenderbufferStorageMultisample(target, samples, internalformat, width, height);
}

void glNamedRenderbufferStorage(GLuint renderbuffer, GLenum internalformat, GLsizei width, GLsizei height) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glNamedRenderbufferStorage, pfn_glNamedRenderbufferStorage, "glNamedRenderbufferStorage", glNamedRenderbufferStorage);
    if (g_real_glNamedRenderbufferStorage == NULL) {
        return;
    }
    if (vgpu_is_enabled() && renderbuffer != 0 && width >= 0 && height >= 0) {
        uint64_t bytes = (uint64_t)width * (uint64_t)height * gl_bytes_per_pixel(internalformat, 0, 0);
        if (!vgpu_update_allocation((uint64_t)renderbuffer, 0, bytes, VGPU_KIND_GL_RENDERBUFFER)) {
            t_gl_oom_error = true;
            return;
        }
    }
    g_real_glNamedRenderbufferStorage(renderbuffer, internalformat, width, height);
}

void glNamedRenderbufferStorageMultisample(GLuint renderbuffer, GLsizei samples, GLenum internalformat,
                                           GLsizei width, GLsizei height) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glNamedRenderbufferStorageMultisample, pfn_glNamedRenderbufferStorageMultisample, "glNamedRenderbufferStorageMultisample", glNamedRenderbufferStorageMultisample);
    if (g_real_glNamedRenderbufferStorageMultisample == NULL) {
        return;
    }
    if (vgpu_is_enabled() && renderbuffer != 0 && width >= 0 && height >= 0) {
        uint64_t mult = (samples > 1) ? (uint64_t)samples : 1ULL;
        uint64_t bytes = (uint64_t)width * (uint64_t)height * mult * gl_bytes_per_pixel(internalformat, 0, 0);
        if (!vgpu_update_allocation((uint64_t)renderbuffer, 0, bytes, VGPU_KIND_GL_RENDERBUFFER)) {
            t_gl_oom_error = true;
            return;
        }
    }
    g_real_glNamedRenderbufferStorageMultisample(renderbuffer, samples, internalformat, width, height);
}

void glDeleteRenderbuffers(GLsizei n, const GLuint *renderbuffers) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glDeleteRenderbuffers, pfn_glDeleteRenderbuffers, "glDeleteRenderbuffers", glDeleteRenderbuffers);
    if (g_real_glDeleteRenderbuffers != NULL) {
        g_real_glDeleteRenderbuffers(n, renderbuffers);
    }
    if (vgpu_is_enabled() && renderbuffers != NULL && n > 0) {
        for (GLsizei i = 0; i < n; i++) {
            if (renderbuffers[i] != 0) {
                vgpu_release_allocation((uint64_t)renderbuffers[i], VGPU_KIND_GL_RENDERBUFFER);
            }
        }
    }
}

/* Render & compute throttling hooks */

void glFlush(void) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glFlush, pfn_glFlush, "glFlush", glFlush);
    if (g_real_glFlush != NULL) {
        g_real_glFlush();
    }
    gl_throttle_submit(1, 4, false, 0);
}

void glFinish(void) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glFinish, pfn_glFinish, "glFinish", glFinish);
    if (g_real_glFinish == NULL) {
        return;
    }
    if (vgpu_is_enabled() && vgpu_sm_limit_percent() < 100) {
        uint64_t t0 = vgpu_monotonic_ns();
        g_real_glFinish();
        uint64_t t1 = vgpu_monotonic_ns();
        gl_throttle_submit(1, 1, true, (t1 > t0) ? (t1 - t0) : 0);
        return;
    }
    g_real_glFinish();
}

void glDispatchCompute(GLuint num_groups_x, GLuint num_groups_y, GLuint num_groups_z) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glDispatchCompute, pfn_glDispatchCompute, "glDispatchCompute", glDispatchCompute);
    if (g_real_glDispatchCompute == NULL) {
        return;
    }
    g_real_glDispatchCompute(num_groups_x, num_groups_y, num_groups_z);
    uint64_t groups = (uint64_t)(num_groups_x ? num_groups_x : 1) *
                      (uint64_t)(num_groups_y ? num_groups_y : 1) *
                      (uint64_t)(num_groups_z ? num_groups_z : 1);
    gl_throttle_submit(groups, 64, false, 0);
}

void glDispatchComputeIndirect(ptrdiff_t indirect) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glDispatchComputeIndirect, pfn_glDispatchComputeIndirect, "glDispatchComputeIndirect", glDispatchComputeIndirect);
    if (g_real_glDispatchComputeIndirect == NULL) {
        return;
    }
    g_real_glDispatchComputeIndirect(indirect);
    gl_throttle_submit(64, 64, false, 0);
}

EGLBoolean eglSwapBuffers(EGLDisplay dpy, EGLSurface surface) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_eglSwapBuffers, pfn_eglSwapBuffers, "eglSwapBuffers", eglSwapBuffers);
    if (g_real_eglSwapBuffers == NULL) {
        return 0;
    }
    if (vgpu_is_enabled() && vgpu_sm_limit_percent() < 100) {
        uint64_t t0 = vgpu_monotonic_ns();
        EGLBoolean ok = g_real_eglSwapBuffers(dpy, surface);
        if (ok) {
            ENSURE_GL_REAL(g_real_glFinish, pfn_glFinish, "glFinish", glFinish);
            if (g_real_glFinish != NULL) {
                g_real_glFinish();
            }
            uint64_t t1 = vgpu_monotonic_ns();
            gl_throttle_submit(4, 1, true, (t1 > t0) ? (t1 - t0) : 0);
        }
        return ok;
    }
    return g_real_eglSwapBuffers(dpy, surface);
}

void glXSwapBuffers(void *dpy, GLXDrawable drawable) {
    vgpu_ensure_init();
    ENSURE_GL_REAL(g_real_glXSwapBuffers, pfn_glXSwapBuffers, "glXSwapBuffers", glXSwapBuffers);
    if (g_real_glXSwapBuffers == NULL) {
        return;
    }
    if (vgpu_is_enabled() && vgpu_sm_limit_percent() < 100) {
        uint64_t t0 = vgpu_monotonic_ns();
        g_real_glXSwapBuffers(dpy, drawable);
        ENSURE_GL_REAL(g_real_glFinish, pfn_glFinish, "glFinish", glFinish);
        if (g_real_glFinish != NULL) {
            g_real_glFinish();
        }
        uint64_t t1 = vgpu_monotonic_ns();
        gl_throttle_submit(4, 1, true, (t1 > t0) ? (t1 - t0) : 0);
        return;
    }
    g_real_glXSwapBuffers(dpy, drawable);
}

/* -------------------------------------------------------------------------
 * eglGetProcAddress / glXGetProcAddress(ARB) / dlsym dispatch
 * ------------------------------------------------------------------------- */

void *eglGetProcAddress(const char *procname);
void *glXGetProcAddress(const unsigned char *procName);
void *glXGetProcAddressARB(const unsigned char *procName);

#define SAVE_GL_REAL_AND_RETURN(field, type, hook_fn)           \
    do {                                                        \
        if (real_fn != NULL && real_fn != (void *)(hook_fn) &&  \
            (field) == NULL) {                                  \
            (field) = (type)real_fn;                            \
        }                                                       \
        return (void *)(hook_fn);                               \
    } while (0)

void *vgpu_lookup_gl_hook(const char *symbol, void *real_fn) {
    if (symbol == NULL) {
        return NULL;
    }
    if (strcmp(symbol, "eglGetProcAddress") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_eglGetProcAddress, pfn_eglGetProcAddress, eglGetProcAddress);
    }
    if (strcmp(symbol, "glXGetProcAddress") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glXGetProcAddress, pfn_glXGetProcAddress, glXGetProcAddress);
    }
    if (strcmp(symbol, "glXGetProcAddressARB") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glXGetProcAddressARB, pfn_glXGetProcAddress, glXGetProcAddressARB);
    }
    if (strcmp(symbol, "glGetError") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glGetError, pfn_glGetError, glGetError);
    }
    if (strcmp(symbol, "glGetIntegerv") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glGetIntegerv, pfn_glGetIntegerv, glGetIntegerv);
    }
    if (strcmp(symbol, "glGetInteger64v") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glGetInteger64v, pfn_glGetInteger64v, glGetInteger64v);
    }
    if (strcmp(symbol, "glBufferData") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glBufferData, pfn_glBufferData, glBufferData);
    }
    if (strcmp(symbol, "glNamedBufferData") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glNamedBufferData, pfn_glNamedBufferData, glNamedBufferData);
    }
    if (strcmp(symbol, "glNamedBufferDataEXT") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glNamedBufferDataEXT, pfn_glNamedBufferData, glNamedBufferDataEXT);
    }
    if (strcmp(symbol, "glBufferStorage") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glBufferStorage, pfn_glBufferStorage, glBufferStorage);
    }
    if (strcmp(symbol, "glNamedBufferStorage") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glNamedBufferStorage, pfn_glNamedBufferStorage, glNamedBufferStorage);
    }
    if (strcmp(symbol, "glNamedBufferStorageEXT") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glNamedBufferStorageEXT, pfn_glNamedBufferStorage, glNamedBufferStorageEXT);
    }
    if (strcmp(symbol, "glDeleteBuffers") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glDeleteBuffers, pfn_glDeleteBuffers, glDeleteBuffers);
    }
    if (strcmp(symbol, "glTexImage2D") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexImage2D, pfn_glTexImage2D, glTexImage2D);
    }
    if (strcmp(symbol, "glTexImage3D") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexImage3D, pfn_glTexImage3D, glTexImage3D);
    }
    if (strcmp(symbol, "glTexImage2DMultisample") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexImage2DMultisample, pfn_glTexImage2DMultisample, glTexImage2DMultisample);
    }
    if (strcmp(symbol, "glTexImage3DMultisample") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexImage3DMultisample, pfn_glTexImage3DMultisample, glTexImage3DMultisample);
    }
    if (strcmp(symbol, "glCompressedTexImage2D") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glCompressedTexImage2D, pfn_glCompressedTexImage2D, glCompressedTexImage2D);
    }
    if (strcmp(symbol, "glCompressedTexImage3D") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glCompressedTexImage3D, pfn_glCompressedTexImage3D, glCompressedTexImage3D);
    }
    if (strcmp(symbol, "glTexStorage2D") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexStorage2D, pfn_glTexStorage2D, glTexStorage2D);
    }
    if (strcmp(symbol, "glTexStorage3D") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexStorage3D, pfn_glTexStorage3D, glTexStorage3D);
    }
    if (strcmp(symbol, "glTexStorage2DMultisample") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexStorage2DMultisample, pfn_glTexStorage2DMultisample, glTexStorage2DMultisample);
    }
    if (strcmp(symbol, "glTexStorage3DMultisample") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTexStorage3DMultisample, pfn_glTexStorage3DMultisample, glTexStorage3DMultisample);
    }
    if (strcmp(symbol, "glTextureStorage2D") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTextureStorage2D, pfn_glTextureStorage2D, glTextureStorage2D);
    }
    if (strcmp(symbol, "glTextureStorage3D") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glTextureStorage3D, pfn_glTextureStorage3D, glTextureStorage3D);
    }
    if (strcmp(symbol, "glDeleteTextures") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glDeleteTextures, pfn_glDeleteTextures, glDeleteTextures);
    }
    if (strcmp(symbol, "glRenderbufferStorage") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glRenderbufferStorage, pfn_glRenderbufferStorage, glRenderbufferStorage);
    }
    if (strcmp(symbol, "glRenderbufferStorageMultisample") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glRenderbufferStorageMultisample, pfn_glRenderbufferStorageMultisample, glRenderbufferStorageMultisample);
    }
    if (strcmp(symbol, "glNamedRenderbufferStorage") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glNamedRenderbufferStorage, pfn_glNamedRenderbufferStorage, glNamedRenderbufferStorage);
    }
    if (strcmp(symbol, "glNamedRenderbufferStorageMultisample") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glNamedRenderbufferStorageMultisample, pfn_glNamedRenderbufferStorageMultisample, glNamedRenderbufferStorageMultisample);
    }
    if (strcmp(symbol, "glDeleteRenderbuffers") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glDeleteRenderbuffers, pfn_glDeleteRenderbuffers, glDeleteRenderbuffers);
    }
    if (strcmp(symbol, "glFlush") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glFlush, pfn_glFlush, glFlush);
    }
    if (strcmp(symbol, "glFinish") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glFinish, pfn_glFinish, glFinish);
    }
    if (strcmp(symbol, "glDispatchCompute") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glDispatchCompute, pfn_glDispatchCompute, glDispatchCompute);
    }
    if (strcmp(symbol, "glDispatchComputeIndirect") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glDispatchComputeIndirect, pfn_glDispatchComputeIndirect, glDispatchComputeIndirect);
    }
    if (strcmp(symbol, "eglSwapBuffers") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_eglSwapBuffers, pfn_eglSwapBuffers, eglSwapBuffers);
    }
    if (strcmp(symbol, "glXSwapBuffers") == 0) {
        SAVE_GL_REAL_AND_RETURN(g_real_glXSwapBuffers, pfn_glXSwapBuffers, glXSwapBuffers);
    }
    return NULL;
}
#undef SAVE_GL_REAL_AND_RETURN

void *eglGetProcAddress(const char *procname) {
    vgpu_ensure_init();
    if (g_real_eglGetProcAddress == NULL) {
        g_real_eglGetProcAddress = (pfn_eglGetProcAddress)vgpu_raw_dlsym(RTLD_NEXT, "eglGetProcAddress");
    }
    if (g_real_eglGetProcAddress == NULL) {
        return NULL;
    }
    void *real_fn = g_real_eglGetProcAddress(procname);
    if (real_fn != NULL && vgpu_is_enabled() && procname != NULL && t_gl_in_proc_addr == 0) {
        void *hook = vgpu_lookup_gl_hook(procname, real_fn);
        if (hook != NULL) {
            return hook;
        }
    }
    return real_fn;
}

void *glXGetProcAddress(const unsigned char *procName) {
    vgpu_ensure_init();
    if (g_real_glXGetProcAddress == NULL) {
        g_real_glXGetProcAddress = (pfn_glXGetProcAddress)vgpu_raw_dlsym(RTLD_NEXT, "glXGetProcAddress");
    }
    if (g_real_glXGetProcAddress == NULL) {
        return NULL;
    }
    void *real_fn = g_real_glXGetProcAddress(procName);
    if (real_fn != NULL && vgpu_is_enabled() && procName != NULL && t_gl_in_proc_addr == 0) {
        void *hook = vgpu_lookup_gl_hook((const char *)procName, real_fn);
        if (hook != NULL) {
            return hook;
        }
    }
    return real_fn;
}

void *glXGetProcAddressARB(const unsigned char *procName) {
    vgpu_ensure_init();
    if (g_real_glXGetProcAddressARB == NULL) {
        g_real_glXGetProcAddressARB = (pfn_glXGetProcAddress)vgpu_raw_dlsym(RTLD_NEXT, "glXGetProcAddressARB");
        if (g_real_glXGetProcAddressARB == NULL) {
            g_real_glXGetProcAddressARB = (pfn_glXGetProcAddress)vgpu_raw_dlsym(RTLD_NEXT, "glXGetProcAddress");
        }
    }
    if (g_real_glXGetProcAddressARB == NULL) {
        return NULL;
    }
    void *real_fn = g_real_glXGetProcAddressARB(procName);
    if (real_fn != NULL && vgpu_is_enabled() && procName != NULL && t_gl_in_proc_addr == 0) {
        void *hook = vgpu_lookup_gl_hook((const char *)procName, real_fn);
        if (hook != NULL) {
            return hook;
        }
    }
    return real_fn;
}

CC ?= gcc
CFLAGS ?= -O2 -Wall -Wextra -fPIC -fvisibility=hidden -pthread
LDFLAGS ?= -shared -Wl,-Bsymbolic-functions -ldl -pthread
OUT ?= libbeta9_vgpu.so
SRCS := vgpu_core.c vgpu_vulkan.c vgpu_gl.c vgpu_cuda.c

.PHONY: all clean

all: $(OUT)

$(OUT): $(SRCS) vgpu_internal.h
	$(CC) $(CFLAGS) -o $@ $(SRCS) $(LDFLAGS)

clean:
	rm -f $(OUT)

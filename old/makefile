# Build with MSVC + nvcc on Windows.
# Run from the "x64 Native Tools Command Prompt for VS":
#   mingw32-make            -> build program.exe
#   mingw32-make debug      -> debug build (run "clean" first)
#   mingw32-make clean      -> delete build output

# CC      = nvcc
# HOSTFLAGS = /W3 /std:c17
# CFLAGS  = -O2 -Xcompiler "$(HOSTFLAGS)"
# LDFLAGS =

# TARGET  = program.exe
# SRCS    = tests.c mem.c array.c utils.c reJson.c
# HEADERS = mem.h array.h
# OBJS    = $(SRCS:.c=.obj)

CC        = nvcc
HOSTFLAGS = -W3 -std:c17
CFLAGS    = -O2 -Xcompiler "$(HOSTFLAGS)"
CUFLAGS   = -O2 -Xcompiler "-W3"
LDFLAGS   =

TARGET  = program.exe
SRCS    = tests.c mem.c array.c utils.c reJson.c
CUSRCS  = vecadd.cu
HEADERS = mem.h array.h reCuda.h
OBJS    = $(SRCS:.c=.obj) $(CUSRCS:.cu=.obj)

# Windows cmd delete; change to "rm -f" if your make runs under sh/bash
RM      = del /Q

.PHONY: all debug clean

all: $(TARGET)

# nvcc links cudart automatically
$(TARGET): $(OBJS)
	$(CC) $(LDFLAGS) $^ -o $@

# # Rebuild any object when a header changes
%.obj: %.c $(HEADERS)
	$(CC) $(CFLAGS) -c $< -o $@

%.obj: %.cu $(HEADERS)
	$(CC) $(CUFLAGS) -c $< -o $@

debug: CFLAGS = -g -O0 -Xcompiler "$(HOSTFLAGS) /Zi"
debug: all

debug: CFLAGS = -g -O0 -Xcompiler "$(HOSTFLAGS) -Zi"
debug: CUFLAGS = -g -G -O0 -Xcompiler "-W3 -Zi"
debug: all

clean:
	$(RM) $(OBJS) $(TARGET) *.pdb
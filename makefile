# Build with MSVC + nvcc on Windows (make runs commands through Git's sh).
# Run from the "x64 Native Tools Command Prompt for VS":
#   mingw32-make            -> build program.exe
#   mingw32-make debug      -> debug build (run "clean" first)
#   mingw32-make clean      -> delete build output

CC        = nvcc
HOSTFLAGS = -W3 -std:c17
CFLAGS    = -O2 -Xcompiler "$(HOSTFLAGS)"
CUFLAGS   = -O2 -Xcompiler "-W3"
LDFLAGS   =

TARGET   = program.exe
BUILDDIR = build
SRCS     = tests.c mem.c array.c utils.c reJson.c
CUSRCS   = vecadd.cu
HEADERS  = mem.h array.h reCuda.h
OBJS     = $(SRCS:%.c=$(BUILDDIR)/%.obj) $(CUSRCS:%.cu=$(BUILDDIR)/%.obj)

.PHONY: all debug clean

all: $(TARGET)

# nvcc links cudart automatically
$(TARGET): $(OBJS)
	$(CC) $(LDFLAGS) $^ -o $@

# Rebuild any object when a header changes
$(BUILDDIR)/%.obj: %.c $(HEADERS) | $(BUILDDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILDDIR)/%.obj: %.cu $(HEADERS) | $(BUILDDIR)
	$(CC) $(CUFLAGS) -c $< -o $@

# Create the build folder if it doesn't exist
$(BUILDDIR):
	mkdir -p $@

debug: CFLAGS = -g -O0 -Xcompiler "$(HOSTFLAGS) -Zi -Fd$(BUILDDIR)/vc.pdb"
debug: CUFLAGS = -g -G -O0 -Xcompiler "-W3 -Zi -Fd$(BUILDDIR)/vc.pdb"
debug: all

clean:
	rm -rf $(BUILDDIR)
	rm -f $(TARGET) $(TARGET:.exe=.lib) $(TARGET:.exe=.exp) *.pdb
# Makefile for the CUDA at Scale batch image edge-detection pipeline.
#
# Builds a single nvcc target that links against CUDA NPP and FreeImage.
# Override the compiler location if CUDA is installed elsewhere, e.g.:
#     make NVCC=/usr/local/cuda-12.2/bin/nvcc

NVCC      ?= /usr/local/cuda/bin/nvcc
CUDA_PATH ?= /usr/local/cuda

SRC_DIR = src
BIN_DIR = bin
TARGET  = $(BIN_DIR)/batch_image_pipeline
SRC     = $(SRC_DIR)/batch_image_pipeline.cu

NVCCFLAGS = -std=c++14 -O2 -I$(CUDA_PATH)/include

# NPP modules (core, image filtering, support, etc.) plus FreeImage for I/O.
LDFLAGS = -L$(CUDA_PATH)/lib64 \
          -lnppc -lnppial -lnppicc -lnppidei -lnppif -lnppig \
          -lnppim -lnppist -lnppisu -lnppitc \
          -lfreeimage -lcudart

.PHONY: all clean help

all: $(TARGET)

$(TARGET): $(SRC)
	mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGET)

help:
	@echo "Available targets:"
	@echo "  make        - Build $(TARGET)"
	@echo "  make clean  - Remove the built binary"
	@echo "  make help   - Show this message"
	@echo ""
	@echo "Override the CUDA toolkit path with:"
	@echo "  make NVCC=/path/to/nvcc CUDA_PATH=/path/to/cuda"

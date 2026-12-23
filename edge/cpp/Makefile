CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -shared -fPIC -march=armv8-a -pthread
TARGET = libpolar_neon.so
SRC = polar_neon.cpp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

clean:
	rm -f $(TARGET)

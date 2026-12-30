ROCM ?= /opt/rocm-6.3.4

engine_demo: engine_demo.cpp
	$(ROCM)/bin/hipcc -std=c++17 -O2 -pthread -o $@ $<

clean:
	rm -f engine_demo

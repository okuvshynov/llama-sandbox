ROCM ?= /opt/rocm-6.3.4

pt_probe: pt_probe.cpp
	$(ROCM)/bin/hipcc -std=c++17 -O2 -pthread -o $@ $<

clean:
	rm -f pt_probe

ROCM ?= /opt/rocm-6.3.4

rs_probe: rs_probe.cpp
	$(ROCM)/bin/hipcc -std=c++17 -O2 -o $@ $<

clean:
	rm -f rs_probe

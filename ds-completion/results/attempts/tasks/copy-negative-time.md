base: bbd0e47
reference: pull request 138
minutes: 30
---
After a reboot, the systemd unit that copies the model to huge pages at boot (scripts/boot) succeeded, but its log has a negative time and an impossible rate:

    Dec 16 11:46:21 shower python3[1044]:    432.5 of 473.5 GiB,  -158 s, 464340410374.00 GB/s
    Dec 16 11:46:31 shower python3[1044]:    465.8 of 473.5 GiB,  -148 s, 500131589334.00 GB/s
    Dec 16 11:46:41 shower python3[1044]:    473.5 of 473.5 GiB,  -138 s, 508376764694.00 GB/s
    Dec 16 11:46:41 shower python3[1044]: copied in -138 s. Run the engine with  -m /dev/hugepages/ds/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf
    Dec 16 11:46:42 shower systemd[1]: Finished ds-completion: the model copied to huge pages.

The copy itself was whole. Find the cause and fix it, and fix the same mistake wherever else it is in the scripts. A copy cannot be run here. Commit your change when it is done, with a message that says what was wrong.

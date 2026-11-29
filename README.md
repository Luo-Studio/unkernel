Morning kernel candidate (GPL-2.0-only; built for testing and rollout review).

unkernel-morning-5272855.wasm (sha256 1a48075d6fb09f0f0994b739311dab2d57a455adc7076574a83131440cb854e7):
  source branch uk-i-disp-combined 5272855 = uk-night-final 41dc144 (see uk-kernel-builds-night README) +
  - uk-i-body ad2a735 9e88744 896bcb9: loads (and, separately, stores) through one base register in a JIT block share
    one data-TLB check over up to 128 bytes (-Dkwemu-jit-tlb-group=N, 0 = old code); base moves by a constant are followed.
  - uk-i-disp b8a02ff: kw_run runs the next plain interpreted block without going back to the loop head; with one block
    per module it no longer tracks region exits.
  kwemu options as the night kernel: -Dkwemu-jit=true -Dkwemu-jit-region-max=1 -Dkwemu-jit-grow=0. Linux as night.
unkernel-morning-5272855.wasm.jitcorpus.gz (sha256 e80bdb6420973bfe994c166c9caa7317fe1edaa0ee9a9bfb27a747b94284f5ca):
  2158 modules, written by this kernel build (a corpus serves only the build that wrote it).
Gates (memo host claude/uk-i-disp 2b7bc56cf, guard pages, kw_randmaps=boot): TestJITMatchesInterpreter +
TestJITMatchesInterpreterPython PASS; go test internal/pkg/linuxrunner/unkernel PASS; unkerneldriver conformance PASS.
A/B vs night: python loop -6% (shared TLB checks), sh loop -3%; interpreter-loop change -2.8..-12% host instructions
(valgrind), within timing noise. Boot with "kw_randmaps=boot" (the platform default).

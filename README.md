Night kernel candidate (GPL-2.0-only; built for testing and rollout review).

unkernel-night-41dc144.wasm (sha256 1f56ed6838ab04fef6610e44750630b09b0353e87abd19904a72d1a6eb999fd2):
  source branch uk-night-final 41dc144 = uk-ship-0059e61 (69d5961) + these kwemu commits (cherry-picked, -x):
  - interpreter (uk-interp d7aba5d fd74aad 8ce7195): a memory op's data-TLB slow path runs outside runOps' switch
    (Next.slow, slowOp), and slowOp reloads the op word; docs in .agents/a64/performance.md.
  - JIT emitter (uk-emit 487d3d9 b4e59ea): CBNZ/TBNZ as one compare; chain cache (a compiled block finds the next
    compiled block with two compares; -Dkwemu-jit-chain-cache, default on).
  - corpus probes (uk-i-corpus 0e1ba9c e84f155 ffb4081): warm blocks ask the host for a cached module after 2^16
    instructions (caps bit 7). A host without caps bit 7 sees no change.
  kwemu options: -Dkwemu-jit=true -Dkwemu-jit-region-max=1 -Dkwemu-jit-grow=0 (preset small, chaining on by default),
  the same as the ship kernel. Linux: the uk-ship-0059e61 series (0001..0058), kw_defconfig, wasm-opt -O2 lowering,
  custom sections (initrd, cmdline, data disk) grafted from the npm 0.2.0-261127-3b71fa5 kernel (graft-sections.py).
Gates (platform host c4000f960, guard pages, kw_randmaps=boot): TestJITMatchesInterpreter (3185 modules, identical
output) and TestJITMatchesInterpreterPython PASS (UNKERNEL_JITDIFF=1); go test internal/pkg/linuxrunner/unkernel PASS;
unkerneldriver conformance (JIT, guard pages) PASS.
A/B against the ship kernel (JIT on, 8 interleaved rounds, load 10-14, median host CPU ms; the ship file run again
as an A/A control): py_startup 1035 -> 1002 (-3.2%), pip --version 7420 -> 7293 (-1.7%), gzip 8 MB 3188 -> 2970
(-6.8%), exec true x1000 4705 -> 4626 (-1.7%); A/A -0.8%, +2.1%, -0.6%, -0.6%.
Boot with "kw_randmaps=boot" (the platform default). Corpus files are per kernel build: write a new
unkernel.wasm.jitcorpus.gz for this kernel (i-corpus-notes.md says how).

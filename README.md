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
Boot with "kw_randmaps=boot" (the platform default).
unkernel-night-41dc144.wasm.jitcorpus.gz (sha256 78a93e0e6f2161dcae45d278ecd3e54dfed32bb36e06e7005b2575f8995901ef):
  the shipped JIT corpus for this kernel build (2170 modules; corpus files serve only the kernel build that wrote them).
  Written by platform claude/project-thread-sq1vnv b860c5dd4 (wazy uk-hop 1e44a2c): unkernel-bench suite -distro alpine
  -data alpine-data.img -jit -guard -cmdline-append kw_randmaps=boot -warmup <DefaultJITWarmup> -cases
  py_startup,pip_version,node_startup,exec_true_300 -reps 2 -mem 1024 -jit-corpus-out. Put it next to the kernel as
  <kernel>.jitcorpus.gz.
On b860c5dd4 with each kernel's own corpus (6 rounds, quiet host, load 0.8-1.0, median CPU ms, ship file again as
A/A): py_startup 836 -> 772 (-7.6%), pip 6404 -> 6368 (-0.6%), gzip 8 MB 3058 -> 2786 (-8.9%), exec true x1000
4381 -> 4330 (-1.2%); A/A -0.7%, +2.7%, -1.0%, +3.0%. Gates on b860c5dd4 with this corpus next to the kernel:
TestJITMatchesInterpreter (3314 modules, 2111 probe hits, identical) + Python, linuxrunner/unkernel PASS;
unkerneldriver PASS except TestChildLoadsJITCorpus, which fails the same way for the ship kernel with its own
shipped corpus (a child loads at most 1024 modules of a 2157-2173 module parent corpus) and passes without a
shipped corpus: a test limit, not the kernel.

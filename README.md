Ship kernel candidate (GPL-2.0-only; built for testing and rollout review).

unkernel-ship-chain-68ff9b1.wasm (sha256 89e2eb650997f8a3c60641bfd7d2771266acff0617c73dd0c45b565c79722ce8):
  source branch uk-kwemu-chain-ship e1652aa = uk-kernel-physcache 68ff9b1 (uk-kwemu-jit-regions + Linux patches
  0057 and 0058) + kwemu block chaining (-Dkwemu-jit-chain, on by default).
  kwemu options: -Dkwemu-jit-region-max=1 -Dkwemu-jit-grow=0 (build.sh --preset small).
  kw_defconfig, wasm-opt -O2 lowering, custom sections grafted from the npm 0.2.0-261127-3b71fa5 kernel
  (graft-sections.py), the same steps as build.sh.
Host: chaining runs only when the host enables wasm tail calls and returns caps bit 64 (platform branch
claude/uk-i-chain); any other host gets the same modules as without chaining. Boot with "kw_randmaps=boot"
(the platform default, UNKERNEL_GUEST_RANDMAPS=boot).
Same source and options (not checked to be byte-identical): services/platform/scripts/unkernel/kernel/build.sh --preset small (patches 0001..0007).

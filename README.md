Ship kernel candidates (GPL-2.0-only; built for testing and rollout review).

SHIP: unkernel-ship-chain-0059e61.wasm (sha256 b08fcdbdbfe725c2118b08234a101ba75ca9ecea75e79acd7adb40ef015259de):
  source branch uk-ship-0059e61 69d5961 = upstream pithings/unkernel 0059e61 + the kwemu region build options
  (from uk-kwemu-jit-regions) + kwemu block chaining (-Dkwemu-jit-chain, on by default) + Linux patches
  mm-offset-mmap_base… (0057) and mm-kw_randmaps-boot… (0058) added to kernel/patches/linux/series.
  kwemu options: -Dkwemu-jit-region-max=1 -Dkwemu-jit-grow=0 (preset small). kwemu source is identical to the
  68ff9b1 build below; Linux differs by upstream's 19 commits (aligned get_user/put_user, kwfb lock,
  kw_defconfig netfilter options: the file is ~0.5 MB larger).
Fallback: unkernel-ship-chain-68ff9b1.wasm (sha256 89e2eb650997f8a3c60641bfd7d2771266acff0617c73dd0c45b565c79722ce8):
  source branch uk-kwemu-chain-ship e1652aa = uk-kernel-physcache 68ff9b1 + kwemu block chaining, same options.
Both: kw_defconfig, wasm-opt -O2 lowering, custom sections (initrd, cmdline, data disk) grafted from the npm
0.2.0-261127-3b71fa5 kernel (graft-sections.py), the same steps as build.sh.
Host: chaining runs only when the host enables wasm tail calls and returns caps bit 64 (platform branch
claude/uk-i-chain); any other host gets the same modules as without chaining. Boot with "kw_randmaps=boot"
(the platform default, UNKERNEL_GUEST_RANDMAPS=boot).

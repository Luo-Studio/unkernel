Built kernels for testing only (GPL-2.0-only; source: branch uk-kwemu-jit-regions, build.sh --preset small).

unkernel-std-randmaps-68ff9b1.wasm (sha256 be3707b6d9787435e7fb32b5c2eb56149db576abbfeeb3420cd4878c76b200cc):
  source branch uk-kernel-physcache 68ff9b1 (uk-kwemu-jit-regions + patches 0057 and 0058), kwemu with the DEFAULT
  region settings (16-block regions, growth on). Boot it with "kw_randmaps=boot" on the kernel command line
  (the platform's default, UNKERNEL_GUEST_RANDMAPS=boot); "norandmaps" also works.
unkernel-rm1-randmaps-68ff9b1.wasm (sha256 d1e99bbc2dd25b1adf2dc8321194525ffc0db73dfcc434a7e509708cadfb76dd):
  same kernel source, kwemu preset small (-Dkwemu-jit-region-max=1 -Dkwemu-jit-grow=0).
Both: kw_defconfig, wasm-opt -O2 lowering, custom sections grafted from the npm 0.2.0-261127-3b71fa5 kernel
(graft-sections.py), the same steps as build.sh.

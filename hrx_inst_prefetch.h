// Instruction prefetch size for gfx12 code objects. The Loom compiler (0.3.0) leaves COMPUTE_PGM_RSRC3.INST_PREF_SIZE at
// 0, so every wave launch fetches its code line by line; weight traffic evicts that code from L2 between dispatches.
// LLVM sets the field to the code size. The HAL passes RSRC3 on unchanged and backs the prefetch range with memory.
#ifndef HRX_INST_PREFETCH_H_
#define HRX_INST_PREFETCH_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline uint64_t hrx_ip_rd(const uint8_t* p, int n) {
  uint64_t v = 0;
  for (int i = n - 1; i >= 0; --i) v = (v << 8) | p[i];
  return v;
}

// Sets INST_PREF_SIZE (bits 4..11, 128-byte units) in every `<kernel>.kd` descriptor of the little-endian ELF64 image
// |elf| to the size of the function `<kernel>`, at most |max_units|. Descriptors that already have a value keep it.
// Returns the number of descriptors changed; an image it does not understand is left alone.
static inline int hrx_hsaco_set_inst_prefetch(uint8_t* elf, size_t len, unsigned max_units) {
  static const uint8_t kIdent[6] = {0x7f, 'E', 'L', 'F', 2, 1};
  if (!elf || len < 64 || memcmp(elf, kIdent, 6) != 0 || !max_units) return 0;
  if (max_units > 255) max_units = 255;
  const uint64_t shoff = hrx_ip_rd(elf + 40, 8), shentsize = hrx_ip_rd(elf + 58, 2), shnum = hrx_ip_rd(elf + 60, 2);
  if (shentsize != 64 || shoff > len || shnum > (len - shoff) / 64) return 0;
  const uint8_t* sh = elf + shoff;
  int changed = 0;
  for (uint64_t s = 0; s < shnum; ++s) {
    const uint8_t* h = sh + s * 64;
    if (hrx_ip_rd(h + 4, 4) != 11) continue;  // SHT_DYNSYM
    const uint64_t off = hrx_ip_rd(h + 24, 8), size = hrx_ip_rd(h + 32, 8), link = hrx_ip_rd(h + 40, 4);
    if (link >= shnum || off > len || size > len - off) continue;
    const uint64_t stro = hrx_ip_rd(sh + link * 64 + 24, 8), strn = hrx_ip_rd(sh + link * 64 + 32, 8);
    if (stro > len || strn > len - stro || strn == 0 || elf[stro + strn - 1] != 0) continue;
    const char* str = (const char*)elf + stro;
    const uint8_t* sym = elf + off;
    const uint64_t n = size / 24;
    for (uint64_t i = 0; i < n; ++i) {
      const uint64_t name = hrx_ip_rd(sym + i * 24, 4), shndx = hrx_ip_rd(sym + i * 24 + 6, 2);
      const uint64_t value = hrx_ip_rd(sym + i * 24 + 8, 8);
      if (name >= strn || shndx == 0 || shndx >= shnum || hrx_ip_rd(sym + i * 24 + 16, 8) != 64) continue;
      const size_t ln = strlen(str + name);
      if (ln < 4 || strcmp(str + name + ln - 3, ".kd") != 0) continue;
      uint64_t code = 0;
      for (uint64_t j = 0; j < n && !code; ++j) {
        const uint64_t nj = hrx_ip_rd(sym + j * 24, 4);
        if (nj < strn && (sym[j * 24 + 4] & 15) == 2 /* STT_FUNC */ && strlen(str + nj) == ln - 3 &&
            memcmp(str + nj, str + name, ln - 3) == 0) {
          code = hrx_ip_rd(sym + j * 24 + 16, 8);
        }
      }
      const uint8_t* sec = sh + shndx * 64;
      const uint64_t addr = hrx_ip_rd(sec + 16, 8), so = hrx_ip_rd(sec + 24, 8), sn = hrx_ip_rd(sec + 32, 8);
      if (!code || value < addr || sn < 64 || value - addr > sn - 64 || so > len || sn > len - so) continue;
      uint8_t* r3 = elf + so + (value - addr) + 44;  // compute_pgm_rsrc3
      uint32_t v = (uint32_t)hrx_ip_rd(r3, 4);
      if ((v >> 4) & 0xffu) continue;
      uint64_t units = code / 128 + (code % 128 != 0);
      if (units > max_units) units = max_units;
      v |= (uint32_t)units << 4;
      for (int b = 0; b < 4; ++b) r3[b] = (uint8_t)(v >> (8 * b));
      ++changed;
    }
  }
  return changed;
}

#endif  // HRX_INST_PREFETCH_H_

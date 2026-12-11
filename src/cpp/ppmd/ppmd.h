#ifndef PPMD_H
#define PPMD_H

#include "byte-model.h"

#include <cstdint>
#include <memory>

namespace PPMD {

struct ppmd_Model;

class PPMD : public ByteModel {
 public:
  PPMD(int order, int memory, const unsigned int& bit_context,
      const std::vector<bool>& vocab, int cut_off = 1);
  ~PPMD();
  void ByteUpdate();
  // Read-only, zero-mutation K-byte speculative draft rollout from current context.
  int PeekDraftK(int k, uint8_t* out_bytes, float* out_conf) const;
 private:
  const unsigned int& byte_;
  std::unique_ptr<ppmd_Model> ppmd_model_;
  std::valarray<int> byte_map_;
  unsigned long long counter_ = 0;
};

} // namespace PPMD

#endif


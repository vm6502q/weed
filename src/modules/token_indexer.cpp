//////////////////////////////////////////////////////////////////////////////////////
//
// (C) Daniel Strano and the Qrack contributors 2026. All rights reserved.
//
// Weed is for minimalist AI/ML inference and backprogation in the style of
// Qrack.
//
// Licensed under the GNU Lesser General Public License V3.
// See LICENSE.md in the project root or
// https://www.gnu.org/licenses/lgpl-3.0.en.html for details.

#include "modules/token_indexer.hpp"
#include "common/parallel_for.hpp"
#include "common/serializer.hpp"
#include "ops/dense.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#if WEED_ENABLE_PTHREAD
#include <future>
#endif

namespace Weed {
TokenIndexer::TokenIndexer(const tcapint &d_model, const tcapint &num_heads_,
                           const tcapint &head_dim_, const tcapint &budget_,
                           const tcapint &group_size_, const real1_f &eps_)
    : num_heads(num_heads_), head_dim(head_dim_), budget(budget_),
      group_size(group_size_), eps(eps_),
      W_qk(std::make_shared<Linear>(d_model, (num_heads_ + 1U) * head_dim_,
                                    false)) {
  check();
  const std::vector<real1> ones(head_dim, ONE_R1);
  const std::vector<tcapint> shape{head_dim};
  q_norm = std::make_shared<Parameter>(ones, shape);
  k_norm = std::make_shared<Parameter>(ones, shape);
}

void TokenIndexer::check() const {
  if (!num_heads || !head_dim || !group_size || (budget < group_size) ||
      (budget % group_size)) {
    throw std::invalid_argument("TokenIndexer needs nonzero sizes, and a "
                                "multiple of group_size for its budget!");
  }
}

std::vector<uint8_t> TokenIndexer::select(const TensorPtr &qk, const RoPE &rope,
                                          const tcapint &B, const tcapint &T) {
  const tcapint d = head_dim;
  const tcapint pairs = rope.rotary_dim >> 1U;
  if ((pairs << 1U) > d) {
    throw std::invalid_argument(
        "TokenIndexer heads are smaller than the rotary embedding!");
  }
  if (keys.empty()) {
    len = 0U;
    partial.assign(B, std::vector<real1>(d, ZERO_R1));
    keys.resize(B);
  } else if (keys.size() != B) {
    throw std::invalid_argument("TokenIndexer batch size changed while its "
                                "state is in use! (Call reset() first.)");
  }

  const std::vector<real1> in = to_heap(qk);
  const std::vector<real1> qw = to_heap(q_norm);
  const std::vector<real1> kw = to_heap(k_norm);
  // Normalize, and apply the rotary embedding for a position. (Unlike in
  // MultiHeadAttention, the first features are the pairs (i, i + pairs).)
  const auto embed = [&](const std::vector<real1> &weight, const tcapint &pos,
                         real1 *row) {
    dense_rms_norm(row, weight.data(), 1U, d, eps, row);
    std::vector<real1> c(pairs), s(pairs);
    rope.get_angles(pos, c.data(), s.data());
    for (tcapint i = 0U; i < pairs; ++i) {
      const real1 x0 = row[i], x1 = row[i + pairs];
      row[i] = c[i] * x0 - s[i] * x1;
      row[i + pairs] = c[i] * x1 + s[i] * x0;
    }
  };

  const tcapint pos0 = len;
  const tcapint total = pos0 + T;
  for (tcapint b = 0U; b < B; ++b) {
    std::vector<real1> &sum = partial[b];
    for (tcapint t = 0U; t < T; ++t) {
      for (tcapint j = 0U; j < d; ++j) {
        sum[j] += in[b + B * (t + T * (num_heads * d + j))];
      }
      const tcapint pos = pos0 + t;
      if ((pos + 1U) % group_size) {
        continue;
      }
      for (real1 &v : sum) {
        v /= (real1)group_size;
      }
      embed(kw, pos + 1U - group_size, sum.data());
      keys[b].insert(keys[b].end(), sum.begin(), sum.end());
      std::fill(sum.begin(), sum.end(), ZERO_R1);
    }
  }
  len = total;

  const tcapint limit = budget / group_size;
  if ((total / group_size) <= limit) {
    return std::vector<uint8_t>();
  }

  std::vector<uint8_t> flags(total * T * B, 0U);
  const auto run_token = [&](const tcapint &i) {
    const tcapint t = i % T;
    const tcapint b = i / T;
    const tcapint end = pos0 + t + 1U;
    const tcapint groups = end / group_size;
    uint8_t *f = flags.data() + i * total;
    if (groups <= limit) {
      std::fill(f, f + end, 1U);
      return;
    }
    std::fill(f + groups * group_size, f + end, 1U);
    std::vector<real1> scores(groups, ZERO_R1), q(d);
    for (tcapint h = 0U; h < num_heads; ++h) {
      for (tcapint j = 0U; j < d; ++j) {
        q[j] = in[b + B * (t + T * (h * d + j))];
      }
      embed(qw, pos0 + t, q.data());
      for (tcapint g = 0U; g < groups; ++g) {
        scores[g] +=
            std::max(ZERO_R1, dense_dot(q.data(), keys[b].data() + g * d, d));
      }
    }
    std::vector<tcapint> order(groups);
    for (tcapint g = 0U; g < groups; ++g) {
      order[g] = g;
    }
    // (If equal, prefer the later tokens.)
    std::nth_element(order.begin(), order.begin() + (limit - 1U), order.end(),
                     [&scores](const tcapint &x, const tcapint &y) {
                       return (scores[x] != scores[y]) ? (scores[x] > scores[y])
                                                       : (x > y);
                     });
    for (tcapint k = 0U; k < limit; ++k) {
      uint8_t *g = f + order[k] * group_size;
      std::fill(g, g + group_size, 1U);
    }
  };

  const tcapint jobs = B * T;
#if WEED_ENABLE_PTHREAD
  const tcapint MIN_WORK = 1U << 18U;
  const tcapint threads =
      std::min(std::min((tcapint)pfControl.GetNumCores(), jobs),
               (jobs * (total / group_size) * num_heads * d) / MIN_WORK);
  std::atomic<tcapint> next(0U);
  const auto run = [&]() {
    for (tcapint i = next++; i < jobs; i = next++) {
      run_token(i);
    }
  };
  std::vector<std::future<void>> futures;
  for (tcapint i = 1U; i < threads; ++i) {
    futures.push_back(std::async(std::launch::async, run));
  }
  run();
  for (std::future<void> &f : futures) {
    f.get();
  }
#else
  for (tcapint i = 0U; i < jobs; ++i) {
    run_token(i);
  }
#endif

  return flags;
}

void TokenIndexer::save(std::ostream &os) const {
  Serializer::write_tcapint(os, num_heads);
  Serializer::write_tcapint(os, head_dim);
  Serializer::write_tcapint(os, budget);
  Serializer::write_tcapint(os, group_size);
  Serializer::write_real1_f(os, eps);
  W_qk->save(os);
  q_norm->save(os);
  k_norm->save(os);
}

TokenIndexerPtr TokenIndexer::load(std::istream &is) {
  TokenIndexerPtr m = std::make_shared<TokenIndexer>();
  Serializer::read_tcapint(is, m->num_heads);
  Serializer::read_tcapint(is, m->head_dim);
  Serializer::read_tcapint(is, m->budget);
  Serializer::read_tcapint(is, m->group_size);
  Serializer::read_real1_f(is, m->eps);
  m->check();
  m->W_qk = std::dynamic_pointer_cast<Linear>(Module::load(is));
  m->q_norm = Parameter::load(is);
  m->k_norm = Parameter::load(is);

  return m;
}
} // namespace Weed

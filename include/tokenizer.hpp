#pragma once

#include <map>
#include <string>
#include <unordered_map>
#include <vector>

using Counts = std::map<std::pair<int, int>, int>;

double get_compression_ratio(const std::vector<int> &tokens,
                             const std::string &text);

Counts count_adj_pair(const std::vector<std::vector<int>> &indices);

void merge_count(std::vector<std::vector<int>> &indices,
                 std::pair<int, int> pair, int new_ind, Counts &count_pairs);
void merge(std::vector<std::vector<int>> &indices, std::pair<int, int> pair,
           int new_ind);

struct BPETokenizerParams {
  std::unordered_map<int, std::string> vocab;
  std::map<std::pair<int, int>, int> merges;
};

BPETokenizerParams train_bpe(const std::string &text, int num_merges);

BPETokenizerParams load_tok(const std::string &path);

class BPETokenizer {
public:
  BPETokenizer(const std::string &text, int num_merges)
      : params(train_bpe(text, num_merges)) {}

  BPETokenizer(const std::string &path) : params(load_tok(path)) {}

  std::vector<int> encode(const std::string &text) const;
  std::string decode(const std::vector<int> &tokens) const;
  void save(const std::string &path) const;
  BPETokenizerParams get_params() const;
private:
  BPETokenizerParams params;
};

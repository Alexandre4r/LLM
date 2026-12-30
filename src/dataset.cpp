#include "../include/dataset.hpp"
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <utility>

std::string load_file(const std::string &file_name) {

  std::ifstream ifs(file_name);
  if (!ifs.is_open()) {
    throw std::runtime_error("Impossible to open file :" + file_name);
}
  std::string text((std::istreambuf_iterator<char>(ifs)),
                   (std::istreambuf_iterator<char>()));

  return text;
}

// Renvoie une paire (train, val) de tableau de tokens le premier de taille
// tokens.size() * percent et le second correspondant au reste des tokens
// (percent doit etre contenu entre 0 et 1)
std::pair<std::vector<int>, std::vector<int>>
create_train_val(const std::vector<int> &tokens, float percent) {
  if (percent < 0.0f || percent > 1.0f) {
  throw std::invalid_argument("percent doit etre entre 0 et 1");
}
  size_t n = tokens.size() * percent;
  std::vector<int> train(tokens.begin(), tokens.begin() + n);
  std::vector<int> val(tokens.begin() + n, tokens.begin() + tokens.size());

  return {train, val};
}

// Renvoie une paire (train, val) de tableau de tokens le premier de taille
// tokens.size() * percent et le second correspondant au reste des tokens
// (percent doit etre contenu entre 0 et 1), avec tokens obtenu en encodant le
// texte avec tokenizer
std::pair<std::vector<int>, std::vector<int>>
create_train_val(const std::string &text, const BPETokenizer &tokenizer,
                 float percent) {
  std::vector<int> tokens = tokenizer.encode(text);
  return create_train_val(tokens, percent);
}

// Renvoie un batch de tokens de dimension batch_size * bloc_size
// et la target associée. 
std::pair<torch::Tensor, torch::Tensor> get_batch(std::vector<int> tokens, int batch_size,
                           int block_size) {
  size_t n = tokens.size();
  if(n<block_size || block_size <= 0 || batch_size <= 0){
    throw std::runtime_error("Error : cannot get batch with the given batch_size and block_size");
  }
  torch::Tensor t_tokens = torch::tensor(tokens);
  torch::Tensor starts = torch::randint(0, n - block_size, batch_size);

  torch::Tensor x = torch::empty({batch_size, block_size}, torch::kLong);
  torch::Tensor y = torch::empty({batch_size, block_size}, torch::kLong);


  for (int i = 0; i < batch_size; i++) {
    int s = starts[i].item<int64_t>();
    x[i] = t_tokens.slice(0, s, s + block_size);
    y[i] = t_tokens.slice(0, s + 1, s + block_size + 1);
  }
  return {x , y};
}
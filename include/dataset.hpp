#pragma once

#include "tokenizer.hpp"
#include <string>
#include <torch/torch.h>
#include <vector>


std::string load_file(const std::string &file_name);

std::pair<std::vector<int>, std::vector<int>>
create_train_val(const std::vector<int> &tokens, float percent);

std::pair<std::vector<int>, std::vector<int>>
create_train_val(const std::string &text, const BPETokenizer &tokenizer,
                 float percent);

std::pair<torch::Tensor, torch::Tensor>
get_batch(std::vector<int> tokens, int batch_size, int block_size);
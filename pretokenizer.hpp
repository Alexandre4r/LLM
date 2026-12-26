#pragma once

#include <string>
#include <vector>

std::vector<std::string> pretokenize(const std::string &text);
std::vector<std::string> pretokenize_file(const std::string &file_name);
#define PCRE2_CODE_UNIT_WIDTH 8

#include "../include/pretokenizer.hpp"
#include <cstring>
#include <fstream>
#include <pcre2.h>
#include <stdexcept>

// Divise le texte en chunks selon le regex pattern. Si une partie du texte ne
// conviens pas au case matching, on l'ajoute sous la forme d'un seul chunk
std::vector<std::string> pretokenize(const std::string &text) {
  std::vector<std::string> chunks;
  std::string pattern = R"( ?\p{N}+| ?\p{L}+| ?[^\p{L}\p{N}\s]+|\s+)";
  int error_code;
  PCRE2_SIZE error_offset;
  pcre2_code *re = pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern.c_str()),
                                 PCRE2_ZERO_TERMINATED, PCRE2_UTF | PCRE2_UCP,
                                 &error_code, &error_offset, nullptr);

  if (re == nullptr) {
    throw std::runtime_error("Compilation du regex impossible");
  }
  pcre2_match_data *match_data =
      pcre2_match_data_create_from_pattern(re, nullptr);

  PCRE2_SIZE offset = 0;
  uint32_t options = 0;
  while (offset < text.size()) {
    if(offset != 0){
      options = PCRE2_NO_UTF_CHECK; //apparement peut ameliorer les perf pour des gros corpus
    }
    int rc = pcre2_match(re, reinterpret_cast<PCRE2_SPTR>(text.c_str()),
                         text.size(), offset, options, match_data, nullptr);

    if (rc <= 0) {
      chunks.push_back(text.substr(offset, text.size() - offset));
      offset = text.size();
    } else {

      PCRE2_SIZE *ovector = pcre2_get_ovector_pointer(match_data);

      PCRE2_SIZE start = ovector[0];
      PCRE2_SIZE end = ovector[1];

      if (offset != start) {
        chunks.push_back(text.substr(offset, start - offset));
      }

      chunks.push_back(text.substr(start, end - start));

      offset = end;
    }
  }
  pcre2_code_free(re);
  pcre2_match_data_free(match_data);
  return chunks;
}

// utilisée uniquement pour des tests inutile dans le projet
std::vector<std::string> pretokenize_file(const std::string &file_name) {
  std::ifstream ifs(file_name);
  std::string text((std::istreambuf_iterator<char>(ifs)),
                   (std::istreambuf_iterator<char>()));

  return pretokenize(text);
}
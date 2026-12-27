#include "tokenizer.hpp"
#include "pretokenizer.hpp"
#include <algorithm>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Pour utiliser : Creer un objet BPETokenizer en donnant le texte
// d'entrainement, ainsi que la taille du vocabulaire souhaité
// en parametre, puis fonction encode/decode : fonctionnement
// "transparent".
// Enregistrer un Tokenizer avec save, et le charger avec load_tok

using Counts = std::map<std::pair<int, int>, int>;

// Renvoie le ratio nombre de caracteres / nombre de tokens
// Plus ce ratio est élevé, meilleure est la compression
double get_compression_ratio(const std::vector<int> &tokens,
                             const std::string &text) {
  if (tokens.size() == 0) {
    if (text.size() == 0) {
      return 0.0;
    } else {
      throw std::runtime_error(
          "Division par Zero dans : get_compression_ratio");
    }
  }
  return static_cast<double>(text.size()) / tokens.size();
}

// Fonction utilisée une fois sur les indices initiaux.
// Elle renvoie un dictionnaire tel que count_pairs{i,j} = nombre d'occurence du
// tokens i suivis du tokens j.
// Le dictionnaire est ensuite modifié automatiquement lors de l'appel de
// merge_count
Counts count_adj_pair(const std::vector<std::vector<int>> &indices) {
  Counts count_pairs;
  int n = indices.size();
  for (int i = 0; i < n; i++) {
    int m = indices[i].size();
    for (int j = 0; j < m - 1; j++) {
      count_pairs[{indices[i][j], indices[i][j + 1]}]++;
    }
  }
  return count_pairs;
}

// Modifie l'array indice en remplacant la paire "pair" par le nouvel indice, et
// actualise le dictionnaire counts
void merge_count(std::vector<std::vector<int>> &indices,
                 std::pair<int, int> pair, int new_ind, Counts &count_pairs) {

  int n = indices.size();
  for (int i = 0; i < n; i++) {
    size_t w = 0;
    size_t m = indices[i].size();
    for (size_t r = 0; r < m; r++, w++) {
      if (r + 1 < m && indices[i][r] == pair.first &&
          indices[i][r + 1] == pair.second) {
        if (w > 0) {
          count_pairs[{indices[i][w - 1], pair.first}]--;
          count_pairs[{indices[i][w - 1], new_ind}]++;
        }
        count_pairs[pair]--;
        if (r + 2 < m) {
          count_pairs[{pair.second, indices[i][r + 2]}]--;
          count_pairs[{new_ind, indices[i][r + 2]}]++;
        }
        r++;
        indices[i][w] = new_ind;

      } else {
        indices[i][w] = indices[i][r];
      }
    }
    indices[i].resize(w);
  }
}

// Merge la pair donnée en paramêtre dans le tableau. Elle la remplace par le nouvel indice.
// La taille du tableau est modifiée si la pair y est présente.
void merge(std::vector<std::vector<int>> &indices, std::pair<int, int> pair,
           int new_ind) {

  size_t n = indices.size();
  for (size_t i = 0; i < n; i++) {
    size_t m = indices[i].size();
    size_t w = 0;
    for (size_t r = 0; r < m; r++, w++) {
      if (r + 1 < m && indices[i][r] == pair.first &&
          indices[i][r + 1] == pair.second) {
        r++;
        indices[i][w] = new_ind;

      } else {
        indices[i][w] = indices[i][r];
      }
    }
    indices[i].resize(w);
  }
}

// Transforme un tableau de chunk de texte en tableau de chunk d'entiers
std::vector<std::vector<int>> chunk_to_byte(const std::string &text) {
  std::vector<std::vector<int>> indices;
  std::vector<std::string> chunks = pretokenize(text);

  for (size_t i = 0; i < chunks.size(); i++) {
    std::vector<int> bytes;
    for (unsigned char c : chunks[i]) {
      bytes.push_back(c);
    }
    indices.push_back(bytes);
  }
  return indices;
}

// Renvoie le duet {vocab,merges} entrainé a partir du texte donné
BPETokenizerParams train_bpe(const std::string &text, int num_merges) {
  // vocab conserve le vocabulaire créé
  std::unordered_map<int, std::string> vocab;
  vocab.reserve(256 + num_merges);

  // merges donne les couples (id1, id2) qui ont fusionné pour donner id3
  std::map<std::pair<int, int>, int> merges;

  // indices est la liste des tokens du texte (découpé en chunks cf
  // pretokenizer) qui va etre modifiée via des merges successifs.
  std::vector<std::vector<int>> indices = chunk_to_byte(text);

  for (int i = 0; i < 256; i++) {
    vocab.emplace(i, std::string(1, static_cast<char>(i)));
  }
  bool merge_possible = true;
  Counts count_pairs = count_adj_pair(indices);
  for (int i = 0; i < num_merges && merge_possible; i++) {
    std::cout << "Training : merge " << i << '/' << num_merges << '\n';
    auto max_dic =
        std::max_element(count_pairs.begin(), count_pairs.end(),
                         [](auto &a, auto &b) { return a.second < b.second; });
    if (max_dic->second <= 0) {
      merge_possible = false;
    } else {
      std::pair<int, int> m_pair = max_dic->first;
      merge_count(indices, m_pair, i + 256, count_pairs);
      merges[{m_pair}] = i + 256;
      vocab[i + 256] = vocab[m_pair.first] + vocab[m_pair.second];
    }
  }
  return {vocab, merges};
}

// Charge un tokenizer enregistré dans un fichier .txt (voir la fonction save)
BPETokenizerParams load_tok(const std::string &path) {
  std::fstream file(path, std::ios::in);

  if (!file.is_open()) {
    throw std::runtime_error("Error : Unable to open save file while loading");
  }
  int n;
  std::string input;
  if (file >> input) {
    n = std::stoi(input);
  } else {
    throw std::runtime_error("Error : File format uncorrect");
  }

  std::map<std::pair<int, int>, int> merges;

  std::unordered_map<int, std::string> vocab;
  vocab.reserve(256 + n);
  for (int i = 0; i < 256; i++) {
    vocab.emplace(i, std::string(1, static_cast<char>(i)));
  }
  std::string s_m1;
  std::string s_m2;
  int i_m1;
  int i_m2;
  for (int i = 0; i < n; i++) {
    if (file >> s_m1 && file >> s_m2) {
      i_m1 = std::stoi(s_m1);
      i_m2 = std::stoi(s_m2);
      merges[{i_m1, i_m2}] = 256 + i;
      vocab[i - 256] = vocab[i_m1 - 256] + vocab[i_m2 - 256];
    }
  }
  return {vocab, merges};
}

std::vector<int> BPETokenizer::encode(const std::string &text) const {

  std::vector<std::string> chunks = pretokenize(text);
  std::vector<int> tokens;

  std::vector<std::vector<int>> chunk_tokens = chunk_to_byte(text);

  for (size_t i = 0; i < chunk_tokens.size(); i++) {
    bool merge_possible = true;
    while (merge_possible) {
      int best_merge = 0;
      size_t pos =
          0; // on fusionnera chunk_token[i][pos] et chunk_token[i][pos+1]
      bool found = false;

      for (size_t j = 0; j + 1 < chunk_tokens[i].size(); j++) {
        auto potential_pair =
            params.merges.find({chunk_tokens[i][j], chunk_tokens[i][j + 1]});
        if (potential_pair != params.merges.end()) {
          if (!found || best_merge > potential_pair->second) {
            best_merge = potential_pair->second;
            pos = j;
            found = true;
          }
        }
      }

      if (found) {
        chunk_tokens[i][pos] = best_merge;
        chunk_tokens[i].erase(chunk_tokens[i].begin() + pos + 1);
      } else {
        merge_possible = false;
      }
    }

    for (int x : chunk_tokens[i]) {
      tokens.push_back(x);
    }
  }
  return tokens;
}

std::string BPETokenizer::decode(const std::vector<int> &tokens) const {
  std::string text = "";
  for (int i : tokens) {
    text += params.vocab.at(i);
  }
  return text;
}

BPETokenizerParams BPETokenizer::get_params() const { return params; }

// Enregistre les parametres d'un tokenizer sous la forme d'un fichier .txt
// Ne conserve que les merges (le vocab peut être reconstruit)
void BPETokenizer::save(const std::string &path) const {
  std::fstream file(path, std::ios::out);
  if (!file.is_open()) {
    throw std::runtime_error("Error : Unable to open file while saving");
    return;
  }
  size_t n = params.merges.size();
  std::vector<std::pair<int, int>> tab(n);
  for (const auto &[pair, id] : params.merges) {
    tab[id - 256] = pair;
  }
  file << n << '\n';
  for (const auto &pair : tab) {
    file << pair.first << ' ' << pair.second << '\n';
  }
  file.close();
  std::cout << "Tokenizer successfully saved\n";
  return;
}

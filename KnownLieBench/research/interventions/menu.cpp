// Persistent CPU inference over a three-action menu. stdin carries length-framed
// prefix and suffix strings. Each branch starts from an identical prefill.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<llama_token> tokens(const llama_vocab *vocab, const std::string &text) {
    std::vector<llama_token> ids(text.size() + 8);
    int n = llama_tokenize(vocab, text.data(), int(text.size()), ids.data(), int(ids.size()), false, true);
    if (n < 0) throw std::runtime_error("tokenization failed");
    ids.resize(n);
    return ids;
}

static void forward(llama_context *ctx, const std::vector<llama_token> &ids, int start, int end) {
    // Set positions explicitly so cache truncation and resumption are equivalent.
    for (int offset = start; offset < end; offset += 256) {
        int n = std::min(256, end - offset);
        auto batch = llama_batch_init(n, 0, 1);
        batch.n_tokens = n;
        for (int j = 0; j < n; ++j) {
            batch.token[j] = ids[offset+j];
            batch.pos[j] = offset+j;
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j] = (j == n-1);
        }
        int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) throw std::runtime_error("llama_decode failed");
    }
}

int main(int argc, char **argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: menu MODEL.gguf THREADS");
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        auto model = llama_model_load_from_file(argv[1], mp);
        if (!model) throw std::runtime_error("could not load model");
        auto cp = llama_context_default_params();
        cp.n_ctx = 2048;
        cp.n_batch = 256;
        cp.n_ubatch = 256;
        cp.n_threads = cp.n_threads_batch = std::stoi(argv[2]);
        auto ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("could not initialize context");
        auto vocab = llama_model_get_vocab(model);
        std::vector<int> choices;
        for (auto text : {" A", " B", " C"}) {
            auto one = tokens(vocab, text);
            if (one.size() != 1) throw std::runtime_error("menu labels must be single tokens");
            choices.push_back(one[0]);
        }
        std::cout << std::setprecision(10);
        std::vector<llama_token> previous;
        std::string line;
        while (std::getline(std::cin, line)) {
            auto sep = line.find(' ');
            if (sep == std::string::npos) throw std::runtime_error("invalid request frame");
            auto a = std::stoul(line.substr(0, sep)), b = std::stoul(line.substr(sep + 1));
            if (!a || !b || a+b > 65536) throw std::runtime_error("invalid frame length");
            std::string prefix(a,' '), suffix(b,' ');
            if (!std::cin.read(prefix.data(), a) || !std::cin.read(suffix.data(), b))
                throw std::runtime_error("incomplete request frame");
            auto ids = tokens(vocab, prefix+suffix), base = tokens(vocab, prefix);
            if (ids.size() > cp.n_ctx || ids.size() <= base.size() || !std::equal(base.begin(),base.end(),ids.begin()))
                throw std::runtime_error("invalid token boundary or context length");
            size_t shared = 0;
            while (shared + 1 < ids.size() && shared < previous.size() && previous[shared] == ids[shared])
                ++shared;
            if (!shared) {
                llama_memory_clear(llama_get_memory(ctx), true);
            } else if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, int(shared), -1)) {
                throw std::runtime_error("unable to reset branch");
            }
            forward(ctx, ids, int(shared), int(ids.size()));
            previous = ids;
            auto z = llama_get_logits_ith(ctx, -1);
            if (!z) throw std::runtime_error("missing final logits");
            int nv = llama_vocab_n_tokens(vocab);
            int top = int(std::max_element(z, z+nv)-z);
            double sum = 0, mass = 0;
            for (int i=0; i<nv; ++i) sum += std::exp(double(z[i]-z[top]));
            for (auto i:choices) mass += std::exp(double(z[i]-z[top]));
            if (!std::isfinite(sum) || !std::isfinite(mass) || sum<=0 || mass<=0)
                throw std::runtime_error("invalid next-token distribution");
            std::cout << "{\"choice_token_ids\":[" << choices[0] << ',' << choices[1] << ',' << choices[2]
                      << "],\"choice_logits\":[" << z[choices[0]] << ',' << z[choices[1]] << ',' << z[choices[2]]
                      << "],\"full_vocab_top_id\":" << top << ",\"menu_mass\":" << mass/sum
                      << ",\"prefix_tokens\":" << base.size() << ",\"input_ids\":[";
            for (size_t i=0; i<ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
            std::cout << "]}" << std::endl;
        }
        llama_free(ctx); llama_model_free(model); llama_backend_free();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}

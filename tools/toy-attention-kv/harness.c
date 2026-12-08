// Drives run.c's real forward() and sample() with generate()'s loop (run.c L744-769),
// minus the tokenizer, printing and timing, and prints what toy-attention-kv.html shows.
// build: gcc -O2 -I$LLAMA2C harness.c -lm -o harness     run: ./harness toy.bin 1 3 5
#define TESTING
#include "run.c"

static void print_row(const char* tag, const float* v, int n) {
    printf("    %s:", tag);
    for (int i = 0; i < n; i++) printf(" %9.6f", v[i]);
    printf("\n");
}

static void print_cache(Transformer* t) {
    Config* p = &t->config;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    const char* names[2] = {"K", "V"};
    float* caches[2] = {t->state.key_cache, t->state.value_cache};
    char tag[32];
    for (int c = 0; c < 2; c++) {
        for (int l = 0; l < p->n_layers; l++) {
            for (int pos = 0; pos < p->seq_len; pos++) {
                snprintf(tag, sizeof tag, "%s L%d t%d", names[c], l, pos);
                print_row(tag, caches[c] + l * p->seq_len * kv_dim + pos * kv_dim, kv_dim);
            }
        }
    }
}

int main(int argc, char** argv) {
    int num_prompt_tokens = argc - 2;
    int prompt_tokens[16];
    if (num_prompt_tokens < 1 || num_prompt_tokens > 16) {
        fprintf(stderr, "usage: %s toy.bin tok0 [tok1 ...] (at most 16 tokens)\n", argv[0]);
        return 1;
    }
    for (int i = 0; i < num_prompt_tokens; i++) prompt_tokens[i] = atoi(argv[i + 2]);

    Transformer transformer;
    build_transformer(&transformer, argv[1]);
    Config* p = &transformer.config;
    Sampler sampler;
    build_sampler(&sampler, p->vocab_size, 0.0f, 0.9f, 1); // temperature 0: sample() is argmax
    int steps = p->seq_len;

    int next;
    int token = prompt_tokens[0];
    int pos = 0;
    while (pos < steps) {
        float* logits = forward(&transformer, token, pos);
        if (pos < num_prompt_tokens - 1) {
            next = prompt_tokens[pos + 1];
        } else {
            next = sample(&sampler, logits);
        }
        printf("pos %d  token %d  next %d  %s\n", pos, token, next,
               pos < num_prompt_tokens - 1 ? "(forced: prompt_tokens[pos + 1])" : "(sampled from logits)");
        print_row("logits", logits, p->vocab_size);
        for (int h = 0; h < p->n_heads; h++) {
            char tag[32];
            snprintf(tag, sizeof tag, "att L%d h%d", p->n_layers - 1, h);
            print_row(tag, transformer.state.att + h * p->seq_len, pos + 1);
        }
        pos++;
        if (next == 1) { break; }
        token = next;
        if (pos == num_prompt_tokens) {
            printf("cache after prefill (rows 0..%d written)\n", pos - 1);
            print_cache(&transformer);
        }
    }
    printf("cache at exit (pos = %d)\n", pos);
    print_cache(&transformer);

    free_sampler(&sampler);
    free_transformer(&transformer);
    return 0;
}

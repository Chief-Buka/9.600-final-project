import re
import numpy as np
import ipdb
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

LANGUAGE_BEGIN_TAG = "<language>"
LANGUAGE_END_TAG = "<language/>"
CODE_BEGIN_TAG = "<code>"
CODE_END_TAG = "<code/>"
PROGRAM_LENGTH_PARAM = 0.1


def create_initial_prompt(init_prompt_template, expr):
    prompt = init_prompt_template + "\n\n"
    prompt += LANGUAGE_BEGIN_TAG + "\n"
    prompt += expr + "\n"
    prompt += LANGUAGE_END_TAG + "\n"
    return prompt

def create_gen_model_prompt(score_prompt, h, nl_expr):
    prompt = score_prompt + "\n\n"
    prompt += CODE_BEGIN_TAG + "\n"
    prompt += h + "\n"
    prompt += CODE_END_TAG + "\n"
    prompt += LANGUAGE_BEGIN_TAG + "\n"
    prompt += nl_expr + "\n"
    prompt += LANGUAGE_END_TAG + "\n"
    return prompt

def sample_from_proposal(prompt, model, tokenizer):
    messages = [
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False 
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=1024,
        do_sample=True,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        min_p=0.0,
    )
    all_ids = generated_ids[:1]
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):] #.to_list()
    logprob, hypothesis = extract_log_probs_and_text(model, all_ids, output_ids, "code")
    return log_prob, hypothesis

# TODO check
def extract_log_probs_and_text(model, all_ids, output_ids, to_extract):
    with torch.no_grad():
        # TODO check
        logits = model(all_ids, logits_to_keep=len(output_ids)+1).logits[0, :-1]
    logp = -F.cross_entropy(logits.float(), output_ids, reduction="none")

    text = tokenizer.decode(output_ids)
    # TODO check
    if to_extract == "code":
        match = list(re.findter(rf"{CODE_BEGIN_TAG}(.*?){CODE_END_TAG}", text, re.S))[-1]
    elif to_extract == "lang":
        match = list(re.findter(rf"{LANGUAGE_BEGIN_TAG}(.*?){LANGUAGE_END_TAG}", text, re.S))[-1]
    start, end = match.span(1)

    ends = [len(tokenizer.decode(output_ids[:i+1])) for i in range(len(output_ids))]
    starts = [0] + ends[:-1]
    mask = torch.tensor([a < end and b > start for a, b in zip(starts, ends)], device=logp.device)

    extracted = match.group(1)
    total_logprob = logp[mask].sum().item()
    return total_logprob, extracted

def score_hypothesis_observation(score_prompt, model, tokenizer):
    m = re.search(r"<tag>(.*?)<tag/>", text, re.S)
    target = m.group(1)

    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    prefix += text[:m.start(1)]    # everything up to and including <tag>

    prefix_ids = tokenizer(prefix, return_tensors="pt").input_ids
    target_ids = tokenizer(target, return_tensors="pt").input_ids
    ids = torch.cat([prefix_ids, target_ids], dim=1).to(model.device)

    n = target_ids.shape[1]
    with torch.no_grad():
        logits = model(ids, logits_to_keep=n + 1).logits[0, :-1]
    logp = -F.cross_entropy(logits.float(), ids[0, -n:], reduction="none")

    total_logprob = logp.sum().item()
    return total_logprob

def prior_log_prob(h):
    program_length = len(h)
    return -PROGRAM_LENGTH_PARAM * program_length

def initialize_pf(num_particles, init_prompt_template, gen_model_prompt_template, nl_expr, model, tokenizer):
    hypotheses = num_particles * [None]
    log_weights = np.zeros(num_particles)
    init_prompt = create_initial_prompt(init_prompt_template, nl_expr)
    for i in range(num_particles):
        proposal_log_prob, h = sample_from_proposal(init_prompt, model, tokenizer)
        score_prompt = create_gen_model_prompt(gen_model_prompt_template, h, nl_expr)
        gen_model_log_prob = score_hypothesis_observation(score_prompt, model, tokenizer) + prior_log_prob(h)
        # gen_model_log_prob = score_hypothesis_observation_pair(score_prompt, model, tokenizer)
        hypotheses[i] = h
        log_weights[i] = gen_model_log_prob - proposal_log_prob
    log_weights /= log_weights.sum()
    return h, log_weights

def update_update_prompt_template(prompt_template, nl_exprs):
    first_nl_exprs = LANGUAGE_BEGIN_TAG + "\n"
    first_nl_exprs += "\n".join(nl_exprs[:-1]) + "\n"
    first_nl_exprs += LANGUAGE_END_TAG + "\n"
    code_template = CODE_BEGIN_TAG + "\n<insert-old-code-here>\n" + CODE_END_TAG + "\n"
    second_nl_exprs = LANGUAGE_BEGIN_TAG + "\n"
    second_nl_exprs += "\n".join(nl_exprs) + "\n"
    second_nl_exprs += LANGUAGE_END_TAG + "\n"
    return first_nl_exprs + code_template + second_nl_exprs

def update_pf(particles, update_prompt_template, gen_model_prompt_template, nl_exprs, model, tokenizer):
    hypotheses = num_particles * [None]
    log_weights = np.zeros(num_particles)
    update_prompt_template = update_update_prompt_template(update_prompt_template, nl_exprs)
    for i, (old_h, _) in enumerate(zip(particles)):
        prompt = re.sub("<insert-old-code-here>", old_h, update_prompt_template)
        proposal_log_prob, h = sample_from_proposal(prompt, model, tokenizer)
        score_prompt = create_gen_model_prompt(gen_model_prompt_template, h, "\n".join(nl_exprs))
        gen_model_log_prob = score_hypothesis_observation(score_prompt, model, tokenizer) + prior_log_prob(h)
        hypotheses[i] = h
        log_weights[i] = gen_model_log_prob - proposal_log_prob
    log_weights /= log_weights
    return h, log_weights

def particle_filter(num_particles, nl_exprs, model, tokenizer, init_prompt_template, update_prompt_template, gen_model_prompt_template):
    ipdb.set_trace()
    all_states = [] # list of dictionaries: full prompt, prev nl exprs, prev prog, current nl exprs, current program
    particles = initialize_pf(num_particles, init_prompt_template, gen_model_prompt_template, nl_exprs[0], model, tokenizer)
    all_states.append({
        "particles": [{"h": h, "lw": lw.item()} for (h, lw) in zip(particles)]
    })
    # lets assume resampling for now
    particles = maybe_resample(particles)
    for i in range(1, len(nl_exprs)):
        particles = update_pf(particles, update_prompt_template, gen_model_prompt_template, nl_exprs[:i+1], model, tokenizer)
        all_states.append({
            "particles": [{"h": h, "lw": lw.item()} for (h, lw) in zip(particles)]
        })
    return all_states

def initialize_lm():
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", device_map="auto")
    return model, tokenizer

def load_initialize_pf_text():
    with open("./lm_prompts/importance-sampling/nl-code-task-1.txt", "r") as f:
        text = f.read()
        text += "\n\n"
    with open("./lm_prompts/importance-sampling/nl-code-examples.txt", "r") as f:
        text += f.read()
        text += "\n\n"
    with open("./lm_prompts/importance-sampling/nl-code-task-2.txt", "r") as f:
        text += f.read()
    return text

def load_update_pf_text():
    with open("./lm_prompts/sequential-monte-carlo/nl-code-task-1.txt", "r") as f:
        text = f.read()
        text += "\n\n"
    with open("./lm_prompts/sequential-monte-carlo/nl-code-examples.txt", "r") as f:
        text += f.read()
        text += "\n\n"
    with open("./lm_prompts/sequential-monte-carlo/nl-code-task-2.txt", "r") as f:
        text += f.read()
    return text

def load_gen_model_text():
    with open("./lm_prompts/gen_model_scoring.txt", "r") as f:
        text = f.read()
    return text

def load_and_prepare_nl_exprs():
    exprs = [
        "WHAT: tall rectangle | WHERE: in the center of the page"
        "WHAT: triangle | WHERE: on top of the rectangle"
        "WHAT: two circles | WHERE: stacked in the upper half of the rectangle"
        "WHAT: two slanted lines | WHERE: from the lower sides of the rectangle, angled down and outward"
    ]
    return exprs

def main():
    print("Loading prompt templates...", end="")
    init_prompt_template = load_initialize_pf_text()
    update_prompt_template = load_update_pf_text()
    gen_model_prompt_template = load_gen_model_text()
    print("done.")
    print("Loading language model")
    model, tokenizer = initialize_lm()
    print("done.")
    print("Loading and formatting natural language expressions...", end="")
    nl_exprs = load_and_prepare_nl_exprs()
    print("done.")
    print("starting smc")
    all_states = particle_filter(5, nl_exprs, model, tokenizer, init_prompt_template, update_prompt_template, gen_model_prompt_template)
    ipdb.set_trace()
    # load all files in, and maybe get terminal args
    # initialize the language model
    # format the natural language exprs to WHAT WHERE format
    # run particle filter, making sure to track the full state at each step: programs, weights, model inputs
    # save all the particle filter full states

if __name__ == "__main__":
    main()

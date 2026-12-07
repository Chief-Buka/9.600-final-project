import re
import json
import numpy as np
import ipdb
from scipy.special import logsumexp
from tqdm import tqdm
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

LANGUAGE_BEGIN_TAG = "<language>"
LANGUAGE_END_TAG = "</language>"
CODE_BEGIN_TAG = "<code>"
CODE_END_TAG = "</code>"
PROGRAM_LENGTH_PARAM = 0.1 #1 - one was too strong based on manual inspection


def create_initial_prompt(init_prompt_template, expr):
    prompt = init_prompt_template + "\n\n"
    prompt += LANGUAGE_BEGIN_TAG + "\n"
    prompt += expr + "\n"
    prompt += LANGUAGE_END_TAG + "\n"
    return prompt

# def create_gen_model_prompt(score_prompt, h, nl_expr):
#     prompt = score_prompt + "\n\n"
#     prompt += CODE_BEGIN_TAG + "\n"
#     prompt += h + "\n"
#     prompt += CODE_END_TAG + "\n"
#     prompt += LANGUAGE_BEGIN_TAG + "\n"
#     prompt += nl_expr + "\n"
#     prompt += LANGUAGE_END_TAG + "\n"
#     return prompt

def sample_from_proposal(prompt, model, tokenizer):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    out = model.generate(
        **model_inputs,
        max_new_tokens=1024,
        do_sample=True,
        temperature=0.7, #0.7 this is recommended by the huggingface model card page but is too deterministic
        top_p=1.0,
        top_k=0,
        return_dict_in_generate=True,
        output_scores=True,   # scores after temperature/top-p/top-k
    )
    output_ids = out.sequences[0, model_inputs.input_ids.shape[1]:]
    logp = model.compute_transition_scores(
        out.sequences, out.scores, normalize_logits=True
    )[0]
    return extract_code(tokenizer, output_ids, logp)

# TODO: check
def extract_code(tokenizer, output_ids, logp):
    text = tokenizer.decode(output_ids)
    matches = list(re.finditer(rf"{CODE_BEGIN_TAG}\n(.*?)\n{CODE_END_TAG}", text, re.S))
    if not matches:
        return None, None
    start, end = matches[-1].span(1)   # code only, no tags

    ends = [len(tokenizer.decode(output_ids[:i+1])) for i in range(len(output_ids))]
    starts = [0] + ends[:-1]
    mask = torch.tensor([a < end and b > start for a, b in zip(starts, ends)], device=logp.device)
    return logp[mask].sum().item(), matches[-1].group(1)

# TODO: check
def score_hypothesis_observation(template, h, nl_expr, model, tokenizer):
    prompt = f"{template}\n\n{CODE_BEGIN_TAG}\n{h.strip()}\n{CODE_END_TAG}\n"
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    ) + LANGUAGE_BEGIN_TAG + "\n"
    target = nl_expr
    prefix_ids = tokenizer(prefix, return_tensors="pt").input_ids
    target_ids = tokenizer(target, return_tensors="pt").input_ids
    ids = torch.cat([prefix_ids, target_ids], dim=1).to(model.device)
    n = target_ids.shape[1]
    with torch.no_grad():
        logits = model(ids, logits_to_keep=n + 1).logits[0, :-1]
    return -F.cross_entropy(logits.float(), ids[0, -n:], reduction="sum").item()

def prior_log_prob(h):
    program_length = len(h.strip())
    return -PROGRAM_LENGTH_PARAM * program_length

def initialize_pf(num_particles, init_prompt_template, gen_model_prompt_template, nl_expr, model, tokenizer):
    hypotheses = num_particles * [None]
    log_weights = np.zeros(num_particles)
    init_prompt = create_initial_prompt(init_prompt_template, nl_expr)
    for i in tqdm(range(num_particles)):
        proposal_log_prob, h = sample_from_proposal(init_prompt, model, tokenizer)
        if h is None:
            log_weights[i] = -np.inf 
            continue
        gen_model_log_prob = score_hypothesis_observation(gen_model_prompt_template, h, nl_expr, model, tokenizer) + prior_log_prob(h)
        hypotheses[i] = h
        log_weights[i] = gen_model_log_prob - proposal_log_prob
    if np.all(np.isneginf(log_weights)):
        raise RuntimeError("No particle produced a valid code block")
    log_weights -= logsumexp(log_weights)
    return hypotheses, log_weights

def update_update_prompt_template(prompt_template, nl_exprs):
    first_nl_exprs = LANGUAGE_BEGIN_TAG + "\n"
    first_nl_exprs += "\n".join(nl_exprs[:-1]) + "\n"
    first_nl_exprs += LANGUAGE_END_TAG + "\n"
    code_template = CODE_BEGIN_TAG + "\n<insert-old-code-here>\n" + CODE_END_TAG + "\n"
    second_nl_exprs = LANGUAGE_BEGIN_TAG + "\n"
    second_nl_exprs += "\n".join(nl_exprs) + "\n"
    second_nl_exprs += LANGUAGE_END_TAG + "\n"
    prompt_template = prompt_template + "\n\n"
    return prompt_template + first_nl_exprs + code_template + second_nl_exprs

def update_pf(particles, update_prompt_template, gen_model_prompt_template, nl_exprs, model, tokenizer):
    hypotheses = len(particles[0]) * [None]
    log_weights = np.zeros(len(hypotheses))
    update_prompt_template = update_update_prompt_template(update_prompt_template, nl_exprs)
    for i, (old_h, _) in tqdm(enumerate(zip(*particles))):
        prompt = update_prompt_template.replace("<insert-old-code-here>", old_h)
        proposal_log_prob, h = sample_from_proposal(prompt, model, tokenizer)
        if h is None:
            log_weights[i] = -np.inf 
            continue
        gen_model_log_prob = score_hypothesis_observation(gen_model_prompt_template, h, "\n".join(nl_exprs), model, tokenizer) + prior_log_prob(h)
        hypotheses[i] = h
        log_weights[i] = gen_model_log_prob - proposal_log_prob
    if np.all(np.isneginf(log_weights)):
        raise RuntimeError("No particle produced a valid code block")
    log_weights -= logsumexp(log_weights)
    return hypotheses, log_weights

def resample(particles):
    hs, log_weights = particles
    probs = np.exp(log_weights)
    new_hs = np.random.choice(hs, size=len(hs), replace=True, p=probs)
    new_particles = (new_hs, np.full(len(hs), -np.log(len(hs))))
    return new_particles

def print_particles(particles, i):
    print(f"Stage: {i}")
    for h, lw in zip(*particles):
        if h is None:
            continue
        print("----------------------------------------------------")
        print(f"Hypothesis: {h.strip()}")
        print(f"Surprisal: {-lw:0.4f}")
        print("----------------------------------------------------")


def particle_filter(num_particles, nl_exprs, model, tokenizer, init_prompt_template, update_prompt_template, gen_model_prompt_template):
    all_states = [] # list of dictionaries: full prompt, prev nl exprs, prev prog, current nl exprs, current program
    particles = initialize_pf(num_particles, init_prompt_template, gen_model_prompt_template, nl_exprs[0], model, tokenizer)
    print_particles(particles, 0)
    all_states.append({
        "particles": [{"h": h, "lw": lw.item()} for (h, lw) in zip(*particles)]
    })
    # lets assume resampling for now
    particles = resample(particles)
    for i in range(1, len(nl_exprs)):
        particles = update_pf(particles, update_prompt_template, gen_model_prompt_template, nl_exprs[:i+1], model, tokenizer)
        print_particles(particles, i)
        all_states.append({
            "particles": [{"h": h, "lw": lw.item()} for (h, lw) in zip(*particles)]
        })
        particles = resample(particles)
    return all_states

def initialize_lm():
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-27B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.6-27B", device_map="auto", torch_dtype="auto")
    return model, tokenizer

def load_initialize_pf_text():
    with open("./lm_prompts/langdef.txt", "r") as f:
        text = f.read()
        text += "\n\n"
    with open("./lm_prompts/importance-sampling/nl-code-task-1.txt", "r") as f:
        text += f.read()
        text += "\n\n"
    with open("./lm_prompts/importance-sampling/nl-code-examples.txt", "r") as f:
        text += f.read()
        text += "\n\n"
    with open("./lm_prompts/importance-sampling/nl-code-task-2.txt", "r") as f:
        text += f.read()
    return text

def load_update_pf_text():
    with open("./lm_prompts/langdef.txt", "r") as f:
        text = f.read()
        text += "\n\n"
    with open("./lm_prompts/sequential-monte-carlo/nl-code-task-1.txt", "r") as f:
        text += f.read()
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
    with open("./inputs/filenames.txt", "r") as f:
        filenames = f.readlines()
    all_inputs = []
    for filename in filenames:
        with open(f"./inputs/{filename.strip()}.json", "r") as f:
            input_dict = json.load(f)
            all_inputs.append(input_dict)
    return all_inputs

    # exprs = [
    #     "WHAT: tall rectangle | WHERE: in the center of the page",
    #     "WHAT: triangle | WHERE: on top of the rectangle",
    #     "WHAT: two circles | WHERE: stacked in the upper half of the rectangle",
    #     "WHAT: two slanted lines | WHERE: from the lower sides of the rectangle, angled down and outward",
    # ]
    # return exprs

def save_model_outputs(outputs, object_id):
    with open(f"./outputs/{object_id}.json", "w") as f:
        json.dump(outputs, f, indent=4)
    print("Saved model outputs.")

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
    nl_exprs_info = load_and_prepare_nl_exprs()
    print("done.")
    print("starting smc")
    for object_info in nl_exprs_info:
        object_id = object_info["object"] + "-" + object_info["id"]
        nl_exprs = object_info["instructions"]
        all_states = particle_filter(10, nl_exprs, model, tokenizer, init_prompt_template, update_prompt_template, gen_model_prompt_template)
        save_model_outputs(all_states, object_id)
    # load all files in, and maybe get terminal args
    # initialize the language model
    # format the natural language exprs to WHAT WHERE format
    # run particle filter, making sure to track the full state at each step: programs, weights, model inputs
    # save all the particle filter full states

if __name__ == "__main__":
    main()

import torch
import torch.nn.functional as F
from typing import Optional, List, Tuple

Device = torch.device

def build_inputs_embeds(model, images: torch.Tensor, input_ids: torch.LongTensor, attention_mask: Optional[torch.Tensor]=None):
    """
    将图片通过 vision_encoder -> qformer -> projection -> 与文本 embedding 拼接
    返回： inputs_embeds [B, Q+L, E], attention_mask_new [B, Q+L]
    """
    # 1) vision_feats: [B, Nv, vision_dim]
    vision_feats = model.vision_encoder(images)          # 你的 vision encoder 接口
    # 2) qformer -> [B, Q, q_dim]
    q_feats = model.qformer(vision_feats)
    # 3) project to llm emb dim: [B, Q, E]
    q_llm = model.query_to_llm(q_feats)                  # 确保这个存在且参数维度正确

    # 4) text embeddings: [B, L, E]
    token_emb = model.text_decoder.get_input_embeddings()
    text_emb = token_emb(input_ids)

    # 5) concat
    inputs_embeds = torch.cat([q_llm, text_emb], dim=1)  # [B, Q+L, E]

    # 6) attention mask: prefix ones + original mask
    B = input_ids.size(0)
    device = input_ids.device
    prefix_mask = torch.ones((B, q_llm.size(1)), dtype=(attention_mask.dtype if attention_mask is not None else torch.long), device=device)
    if attention_mask is None:
        attention_mask = torch.ones((B, input_ids.size(1)), device=device, dtype=prefix_mask.dtype)
    attention_mask_new = torch.cat([prefix_mask, attention_mask], dim=1)

    return inputs_embeds, attention_mask_new


# ----------------------
# 方法 A: 使用 HuggingFace generate（较简单）
# ----------------------
def generate_with_hf(model, tokenizer, images: torch.Tensor, prompt: str = "Describe this image:", max_new_tokens: int = 30,
                     num_beams: int = 1, do_sample: bool = False, temperature: float = 1.0, top_k: int = 50, device: Device = torch.device("cuda")):
    """
    如果 HF 的 generate 支持 inputs_embeds，这里直接调用（通常最简单）。
    你需要把 prompt tokenized 并传入 build_inputs_embeds 构造 inputs_embeds。
    """
    model.eval()
    model.to(device)
    # prepare text inputs
    enc = tokenizer(prompt, return_tensors="pt", padding=True)
    input_ids = enc["input_ids"].to(device)        # [1, L]
    attention_mask = enc["attention_mask"].to(device)

    # build inputs_embeds
    inputs_embeds, attn_mask = build_inputs_embeds(model, images.to(device), input_ids, attention_mask)

    # Some HF versions/models accept inputs_embeds in generate; pass attention_mask too.
    # If your HF model doesn't accept it, you'll get an error and should use method B below.
    generate_kwargs = dict(
        inputs_embeds=inputs_embeds,
        attention_mask=attn_mask,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        do_sample=do_sample,
        temperature=temperature,
        top_k=top_k,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    with torch.no_grad():
        # 关键：部分HF版本需要把model.text_decoder作为generate的对象
        outputs = model.text_decoder.generate(**generate_kwargs)

    # 若 generate 返回 token ids，解码时注意去掉 prefix tokens length
    # 生成的序列包含原始 prompt tokens + 新生成 tokens
    gen = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return gen


# ----------------------
# 方法 B: 手写 autoregressive 解码（你来实现采样策略）
# ----------------------
def autoreg_generate_manual(model, tokenizer, images: torch.Tensor, prompt: str = "Describe this image:",
                             max_new_tokens: int = 30, device: Device = torch.device("cuda"),
                             sample_method: str = "greedy",  # 'greedy' | 'top-k' | 'top-p' | 'beam' (beam would be more work)
                             top_k: int = 50, top_p: float = 0.9, temperature: float = 1.0):
    """
    逐步调用 text_decoder，手工实现 sampling loop。
    关键步骤留空（由你实现）：如何从 logits 中采样 next_token（sample_step）。
    """
    model.eval()
    model.to(device)
    # tokenize prompt
    enc = tokenizer(prompt, return_tensors="pt", padding=True)
    input_ids = enc["input_ids"].to(device)       # [B, L]
    attention_mask = enc["attention_mask"].to(device)

    # initial inputs_embeds containing prefix q_llm + prompt embeddings
    inputs_embeds, attn_mask = build_inputs_embeds(model, images.to(device), input_ids, attention_mask)
    B, total_len, E = inputs_embeds.shape
    # We'll maintain dynamic inputs_embeds tensor as we append new token embeddings at each step.

    # Retrieve token embedding matrix or embedding layer to convert predicted token id -> embedding
    token_emb_layer = model.text_decoder.get_input_embeddings()

    # current_input_embeds holds the embeddings for already generated tokens (initially = inputs_embeds)
    current_inputs = inputs_embeds  # [B, Q+L, E]
    current_mask = attn_mask       # [B, Q+L]

    generated_ids = []  # store generated token ids per time step

    for step in range(max_new_tokens):
        # 1) Forward through text_decoder to get logits for the last token
        # Note: Many HF causal models return logits over vocabulary when passing inputs_embeds.
        outputs = model.text_decoder(inputs_embeds=current_inputs, attention_mask=current_mask, return_dict=True)
        logits = outputs.logits  # shape [B, seq_len, vocab_size]
        # We need logits for the last position
        last_logits = logits[:, -1, :]  # [B, V]

        # 2) --- 关键：从 last_logits 采样 next_token ---
        #     你来实现 sample_step()：根据 sample_method/top_k/top_p/temperature 返回 token_ids [B]
        next_tokens = sample_step(last_logits, method=sample_method, top_k=top_k, top_p=top_p, temperature=temperature)
        # ------------------------------------------------------

        # 3) 将 next_tokens append 到 generated_ids
        generated_ids.append(next_tokens.unsqueeze(1))  # shape [B,1]

        # 4) 将 next_tokens 转换为 embeddings 并拼接到 current_inputs（注意 device/dtype）
        next_emb = token_emb_layer(next_tokens)  # [B, E]
        next_emb = next_emb.unsqueeze(1)         # [B, 1, E]
        current_inputs = torch.cat([current_inputs, next_emb], dim=1)  # [B, seq_len+1, E]

        # 5) 更新 attention mask： append ones
        next_mask = torch.ones((B, 1), dtype=current_mask.dtype, device=current_mask.device)
        current_mask = torch.cat([current_mask, next_mask], dim=1)

        # 6) 如果所有样本都生成了 eos_token，可以提前 break（可选）
        if (next_tokens == tokenizer.eos_token_id).all():
            break

    # 合并生成的 token ids
    gen_ids = torch.cat(generated_ids, dim=1)  # [B, T]
    # 如果你想返回完整 sequence (prompt tokens + gen tokens), 你需要拼接 input_ids and gen_ids
    # 这里我们只返回解码出的 tokens（去掉 prompt tokens）
    decoded = [tokenizer.decode(ids, skip_special_tokens=True) for ids in gen_ids]
    return decoded


# ----------------------
# 你需要实现的 sampling 子函数（关键手撕部分）
# ----------------------
def sample_step(logits: torch.Tensor, method: str = "greedy", top_k: int = 50, top_p: float = 0.9, temperature: float = 1.0) -> torch.LongTensor:
    """
    logits: [B, V]
    返回: next_token_ids: [B]
    说明（你需要实现这部分）：
      - 对 logits 做 temperature 缩放： logits = logits / temperature
      - 对不同方法实现：
            'greedy' : argmax
            'top-k'  : zero out beyond top_k then softmax sample
            'top-p'  : nucleus sampling: sort probs, keep cumulative prob <= top_p
            'beam'   : 如果要实现 beam，需要维护 beam states（复杂，可先不实现）
    注意：返回的类型是 torch.LongTensor 在 device=logits.device
    """
    # ====== TODO: 你实现采样逻辑并返回 next_token_ids ======
    logits = logits / temperature
    probs = F.softmax(logits, dim=-1)
    if method == "greedy":
        samples = torch.argmax(probs, dim=-1)
    if method == "top-k":
        topk_probs, topk_idx = torch.topk(probs, top_k)
        topk_probs = topk_probs / torch.sum(topk_probs, dim=-1, keepdim=True)
        samples = torch.multinomial(topk_probs, num_samples=1).squeeze(1)
        samples = torch.gather(topk_idx, dim=-1, index=samples.unsqueeze(-1)).squeeze(-1)
    if method == "top-p":
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        mask = cumulative_probs > top_p
        sorted_probs[mask] = 0
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        samples = torch.multinomial(sorted_probs, num_samples=1).squeeze(1)
        samples = torch.gather(sorted_idx, dim=-1, index=samples.unsqueeze(-1)).squeeze(-1)


    # if method == "beam":

    # raise NotImplementedError("请实现 sample_step 中的采样逻辑")
    # pass
    return samples

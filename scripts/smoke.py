"""Stage 0 smoke test: model load, hook-point check, SAE load and sanity metrics."""
import argparse
import gc
import math
import time

import torch
from sae_lens import SAE
from transformers import AutoModelForCausalLM, AutoTokenizer

from roastlm import config as C
from roastlm.activations import capture_resid_post
from roastlm.runlog import log_run

TEXTS = [
    "Москва расположена на реке Москве и является крупнейшим городом России. Здесь живёт более двенадцати "
    "миллионов человек. В городе много музеев, театров и парков, а метро считается одним из самых красивых "
    "в мире. Зимой температура часто опускается ниже нуля, а летом стоит тёплая и солнечная погода.",
    "Хлеб выпекают из муки, воды, соли и дрожжей. Сначала замешивают тесто и оставляют его на несколько часов "
    "подняться. Затем тесто формируют и отправляют в разогретую духовку. Готовый хлеб должен немного остыть, "
    "прежде чем его нарежут и подадут к столу вместе с маслом или сыром.",
    "Алматы — Қазақстандағы ең ірі қала, ол Іле Алатауының етегінде орналасқан. Қалада көптеген университеттер, "
    "музейлер мен театрлар бар. Көктемде жабайы алма ағаштары гүлдейді, ал қыста таудағы шаңғы жолдарына "
    "көптеген адам келеді. Қала халқы әртүрлі мәдениетті сыйлайды.",
    "Қазақстанның даласы өте кең және ашық. Жаз мезгілінде ауа райы ыстық болады, ал қыста қатты суық "
    "түседі. Дәстүрлі тағамдардың бірі — бесбармақ, оны қонақтар келгенде дайындайды. Бұл тағам ет пен "
    "қамырдан жасалады және шай мен бірге беріледі.",
    "The water cycle describes how water moves between the oceans, the atmosphere and the land. Heat from the "
    "sun makes water evaporate, and the vapour rises and cools into clouds. When the droplets grow heavy "
    "enough they fall as rain or snow, and rivers eventually carry the water back to the sea.",
    "A library is a collection of books and other materials that people can borrow or read on site. Many "
    "libraries also offer quiet study rooms, public computers and events for children. Librarians help "
    "visitors find information and organise the collection so that every book has its own place on a shelf.",
]
PROMPT = ("Заказал доставку продуктов. Курьер опоздал на два часа, молоко пришло тёплым, "
          "а пакет был порван. Очень недоволен сервисом.")


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def evr(x, xhat):
    return (1 - ((x - xhat) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)

    with log_run("smoke", vars(args)) as run:
        m = run.metrics
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
        model = AutoModelForCausalLM.from_pretrained(
            C.MODEL_ID, revision=C.MODEL_REVISION, torch_dtype=dtype
        ).to(args.device).eval()
        m["t_load_model_s"] = round(time.perf_counter() - t0, 2)
        assert model.config.num_hidden_layers == C.N_LAYERS, model.config.num_hidden_layers
        assert model.config.hidden_size == C.D_MODEL, model.config.hidden_size
        assert len(model.model.layers) == C.N_LAYERS

        # b. capture, one paragraph at a time, no padding
        t0 = time.perf_counter()
        acts = {L: [] for L in C.SAE_LAYERS}
        n_tokens = []
        for text in TEXTS:
            ids = tok(text, return_tensors="pt").input_ids.to(args.device)
            assert (ids == tok.bos_token_id).sum().item() == 1 and ids[0, 0] == tok.bos_token_id
            n_tokens.append(ids.shape[1])
            got = capture_resid_post(model, ids, C.SAE_LAYERS)
            # c. hook-point check against output_hidden_states of the same kind of pass
            with torch.no_grad():
                hs = model(input_ids=ids, output_hidden_states=True).hidden_states
            for L in C.SAE_LAYERS:
                assert got[L].shape == (1, ids.shape[1], C.D_MODEL), got[L].shape
                assert torch.allclose(got[L], hs[L + 1], rtol=1e-3, atol=1e-3), f"hook mismatch at layer {L}"
                acts[L].append(got[L][0, 1:].float().cpu())  # drop BOS
        m["t_capture_s"] = round(time.perf_counter() - t0, 2)
        m["n_tokens"] = n_tokens
        assert all(50 <= n <= 160 for n in n_tokens), n_tokens
        acts = {L: torch.cat(v) for L, v in acts.items()}
        for L, x in acts.items():
            assert torch.isfinite(x).all(), f"non-finite activations at layer {L}"

        # d. SAEs
        table = []
        m["l0"], m["evr"], m["evr_wrong_layer"], m["t_sae_s"] = {}, {}, {}, {}
        for L in C.SAE_LAYERS:
            t0 = time.perf_counter()
            sae = SAE.from_pretrained(
                release=C.SAE_RELEASE, sae_id=C.sae_id(L), device=args.device
            )
            assert sae.cfg.d_in == C.D_MODEL and sae.cfg.d_sae == C.D_SAE, (sae.cfg.d_in, sae.cfg.d_sae)
            assert tuple(sae.W_enc.shape) == (C.D_MODEL, C.D_SAE), tuple(sae.W_enc.shape)
            assert tuple(sae.W_dec.shape) == (C.D_SAE, C.D_MODEL), tuple(sae.W_dec.shape)
            assert sae.cfg.metadata.hook_name == f"blocks.{L}.hook_resid_post", sae.cfg.metadata.hook_name
            assert sae.cfg.metadata.model_name == C.MODEL_ID, sae.cfg.metadata.model_name
            assert sae.W_enc.dtype == torch.float32, sae.W_enc.dtype

            def run_sae(x):
                with torch.no_grad():
                    z = sae.encode(x.to(args.device))
                    xhat = sae.decode(z)
                return z.cpu(), xhat.cpu()

            z, xhat = run_sae(acts[L])
            l0 = (z != 0).float().sum(-1).mean().item()
            own = evr(acts[L], xhat)
            wrong = {}
            for other in C.SAE_LAYERS:
                if other != L:
                    wrong[other] = evr(acts[other], run_sae(acts[other])[1])
            sync(args.device)
            m["l0"][L], m["evr"][L] = round(l0, 2), round(own, 4)
            m["evr_wrong_layer"][L] = {k: round(v, 4) for k, v in wrong.items()}
            m["t_sae_s"][L] = round(time.perf_counter() - t0, 2)
            table.append((L, l0, own, max(wrong.values())))
            assert all(math.isfinite(v) for v in (l0, own, *wrong.values())), f"non-finite metric, layer {L}"
            assert l0 > 0, f"L0 = {l0} at layer {L}"
            assert own > 0.5, f"explained variance {own:.3f} <= 0.5 at layer {L}"
            assert own > max(wrong.values()), f"layer {L}: own {own:.3f} <= wrong-layer {wrong}"
            del sae, z, xhat
            gc.collect()
            if args.device == "mps":
                torch.mps.empty_cache()

        # e. generation check (output is printed, not logged)
        chat = tok.apply_chat_template(
            [{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True
        )
        ids = tok(chat, return_tensors="pt", add_special_tokens=False).input_ids.to(args.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=60, do_sample=False)
        m["t_generate_s"] = round(time.perf_counter() - t0, 2)
        print("\nGeneration:", tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))

        # g. table
        print(f"\n{'layer':>5} {'L0':>8} {'EVR':>7} {'best wrong-layer EVR':>21}")
        for L, l0, own, w in table:
            print(f"{L:>5} {l0:>8.1f} {own:>7.3f} {w:>21.3f}")
        print("PASS")


if __name__ == "__main__":
    main()

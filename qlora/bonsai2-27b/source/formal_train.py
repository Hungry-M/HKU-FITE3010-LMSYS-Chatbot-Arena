"""Run the Bonsai PTQ1_0 preference experiment on the locked Qwen R folds."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

STAGE = Path(__file__).resolve().parent


def attach_sources(notebook, output):
    cell = json.loads(notebook.read_text())["cells"][2]
    assignment, = ast.parse("".join(cell["source"])).body
    if assignment.targets[0].id != "SOURCE_FILES":
        raise ValueError("Unexpected embedded arena sources")
    for name, contents in ast.literal_eval(assignment.value).items():
        path = output / name
        if not path.is_relative_to(output) or ".." in path.parts:
            raise ValueError(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
    return output / "src"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("launch", "train", "score"))
    for key in ("root", "input", "output", "model", "tokenizer", "native"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    return parser.parse_args()


def launch(args):
    with TemporaryDirectory(prefix="bonsai-locked-arena-") as tmp:
        source = attach_sources(args.root/"qwen_f0.ipynb", Path(tmp))
        options = [val for k,v in vars(args).items() if k != "mode" for val in [f"--{k}", str(v)]]
        command = [sys.executable,"-m","torch.distributed.run","--standalone","--nproc-per-node=2",
                   str(Path(__file__).resolve()),"train",*options]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(source),os.environ.get("PYTHONPATH","")]))
        subprocess.run(command, check=True, env=env)
        subprocess.run([*command[:-1-len(options)], "score", *options], check=True, env=env)


def runtime(args):
    import csv
    from contextlib import nullcontext
    from datetime import timedelta
    from time import perf_counter
    import traceback
    import numpy as np
    import pandas as pd
    import torch
    import torch.distributed as dist
    from torch.nn import functional as F
    from torch.nn.parallel import DistributedDataParallel
    from transformers import AutoTokenizer

    sys.path.insert(0,str(args.input))
    from continue_arena16k import external_rows, get_encoder, id_sha, load_inputs
    from arena.gemma4_f0_checkpoint import read_checkpoint, restore_checkpoint, write_checkpoint
    from arena.gemma4_f0_plan import F0Epoch, atomic_write, check_train_csv, ddp_batch, learning_rate
    from arena.llm_f0 import PreferenceEncoder, load_f0
    from arena.qwen_f0_cli import QWEN_SETTINGS, SPLIT
    from packed_model import BonsaiPreference, MODEL_SHA256
    from probe_ptq import Header

    def write_json(path,payload):
        atomic_write(path,lambda handle: handle.write((json.dumps(payload,indent=2,allow_nan=False)+"\n").encode()))

    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda",rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if torch.cuda.device_count()!=2 or "3090" not in torch.cuda.get_device_name(device):
        raise ValueError("The formal manifest expects two RTX 3090s")
    dist.init_process_group("nccl",device_id=device,timeout=timedelta(minutes=40))

    def primary(action):
        failure = [None]
        if rank==0:
            try:
                action()
            except Exception:
                failure[0] = traceback.format_exc()
        dist.broadcast_object_list(failure,src=0,device=device)
        if failure[0]:
            raise RuntimeError(f"Rank 0: {failure[0]}")

    train_csv=args.root/"train.csv"
    check_train_csv(train_csv)
    official, validation=load_f0(train_csv,SPLIT)
    official["id"] = official["id"].astype(str)
    validation["id"] = validation["id"].astype(str)
    locked=load_inputs(args_with_inputs(args),["external_train.jsonl","official_review.txt","external_eval.jsonl"])
    if id_sha(sorted(validation["id"])) != locked["official_eval_ids_set_sha"]:
        raise ValueError("Official eval ID set differs from Qwen R")
    ids=(args.input/"official_review.txt").read_text().splitlines()
    if len(set(ids))!=4096 or id_sha(ids)!=locked["official_review"]["id_sha"]:
        raise ValueError("Official review ID set differs from Qwen R")
    args.output.mkdir(parents=True,exist_ok=True)
    reference=get_encoder(1024 if args.mode=="train" else 1536,QWEN_SETTINGS)
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    with args.model.open("rb") as handle:
        metadata,_,_=Header(handle).parse(("tokenizer.ggml.bos_token_id","tokenizer.ggml.add_bos_token"))
    tokenizer.bos_token_id = metadata.get("tokenizer.ggml.bos_token_id") if metadata.get("tokenizer.ggml.add_bos_token") else None
    encoder=PreferenceEncoder(tokenizer,reference.tokenizer,reference.max_tokens)
    encoder.tokenizers=(tokenizer,*reference.tokenizers)

    def encode(row, swap, encoder=encoder):
        return encoder.encode(row.prompt,row.response_a,row.response_b,int(row.label),swap=swap)

    tables = [("A",official,1906,1e-4),
              ("B",external_rows(args_with_inputs(args),"external_train",locked),1024,2e-5),
              ("C",official.set_index("id").loc[ids].reset_index(),256,1e-5)]
    provenance = {"gguf_sha256":MODEL_SHA256,"tokenizer_sha256":sha(args.tokenizer/"tokenizer.json"),
                  "tokenizer_config_sha256":sha(args.tokenizer/"tokenizer_config.json"),
                  "text_config_sha256":sha(args.tokenizer/"config.json"),"program_sha256":sha(Path(__file__)),
                  "model_code_sha256":sha(STAGE/"packed_model.py"),"codec_code_sha256":sha(STAGE/"probe_ptq.py"),
                  "notebook_sha256":sha(args.root/"qwen_f0.ipynb"),"train_csv_sha256":sha(train_csv),
                  "torch":str(torch.__version__),"cuda":torch.version.cuda}
    def verify_base():
        if sha(args.model)!=MODEL_SHA256:
            raise ValueError("Expected the exact official PTQ1_0 weight digest")
        print(f"Frozen base verified: {MODEL_SHA256}",flush=True)

    primary(verify_base)

    def prepare_reference(frame,epoch):
        # These are inputs from the first actual optimizer batch, before any updates.
        selected=epoch.order[:16]
        directory=args.output/"native_reference"
        directory.mkdir(exist_ok=True)
        keys=[]
        for index in selected[:4]:
            row=frame.iloc[int(index)]
            pack=encode(row,bool(epoch.swaps[index]))
            key=f"row_{row.id}"
            keys.append(key)
            (directory/f"{key}.ids").write_text(" ".join(map(str,pack.input_ids))+"\n")
        (directory/"keys.txt").write_text("\n".join(keys)+"\n")
        env=dict(os.environ,GGML_CUDA_PTQ1_0_MMQ_MAX_BATCH="0",GGML_CUDA_NORM_FWHT_Q8="0",
                 GGML_CUDA_FWHT_FUSION="0",BONSAI_REFERENCE_FULL_PREFILL="1")
        with (directory/"native.log").open("w") as stream:
            subprocess.run([str(args.native),str(args.model),str(directory/"keys.txt"),str(directory),
                            str(directory),"--ids"],check=True,stdout=stream,stderr=stream,env=env,timeout=300)

    def parity(model):
        directory=args.output/"native_reference"
        codec = model.verify_projections()
        write_json(directory/"codec.json",codec)
        print("PTQ decode, forward, and input gradient validated at all three packed widths",flush=True)
        measurements=[]
        model.eval()
        with torch.inference_mode():
            for key in (directory/"keys.txt").read_text().splitlines():
                values=[int(x) for x in (directory/f"{key}.ids").read_text().split()]
                orig=np.fromfile(directory/f"{key}.f32",dtype="<f4")[17408+5120:].reshape(65,5120)
                trace={}
                final=model.hidden(torch.tensor([values],device=device),trace)
                golden=torch.tensor(orig[0],device=device)
                relative=lambda a,b: float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-8))
                final_error=relative(final[0],golden)
                prob_error=float((model.head(final.float()).softmax(-1)-model.head(golden).softmax(-1)).abs().max())
                measures=[relative(trace[i],torch.from_numpy(orig[i+1])) for i in range(64)]
                measurements.append({"id":key,"tokens":len(values),"relative_l2":final_error,
                                     "probability_max_delta":prob_error,"layer_relative_l2":measures})
                print(f"Native {key}: relative L2 {final_error:.6g}, probability delta {prob_error:.6g}; "
                      f"first layer {measures[0]:.6g}",flush=True)
        write_json(directory/"parity.json",measurements)
        # Prism accumulates residuals in FP32 and uses different recurrent kernels.
        # Check end-to-end agreement at FP16 precision in addition to the exact byte
        # decoder and explicit projection gradient checks above.
        if not all(m["relative_l2"]<.01 and m["probability_max_delta"]<.0025
                   and max(m["layer_relative_l2"])<.02 for m in measurements):
            raise ValueError("Bonsai zero-adapter graph exceeds native comparison tolerance")

    try:
        checkpoint_a = args.output/"A/latest.pt"
        if args.mode=="train" and not checkpoint_a.exists():
            primary(lambda: prepare_reference(tables[0][1],F0Epoch(len(official),16,42)))

        torch.manual_seed(42)
        model=BonsaiPreference(args.model,args.tokenizer/"config.json",device)
        trainable=model.trainable()
        if rank==0:
            print(f"Loaded {len(model.projections)} trainable projections across {len(model.text.layers)} layers, "
                  f"{sum(p.numel() for p in trainable.values()):,} trainable parameters",flush=True)
        if args.mode=="train":
            if not checkpoint_a.exists():
                primary(lambda: parity(model))
            ddp=DistributedDataParallel(model,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True)
            for name,frame,steps,lr in tables:
                directory=args.output/name
                parent="" if name=="A" else sha(args.output/("A" if name=="B" else "B")/"adapter.pt")
                plan={"fold":0,"f0_training_rows":len(frame),"optimizer_updates_planned":steps,
                      "training_gpu_count":2,"training_ids_sha256":id_sha(frame["id"]),"parent_sha256":parent}
                manifest={**provenance,"plan":plan,"settings":{"effective_batch_size":16,"lr":lr,"max_tokens":1024,
                                                               "rank":16,"alpha":32,"dropout":.05,"seed":42}}
                epoch=F0Epoch(len(frame),16,42)
                if epoch.updates!=steps:
                    raise ValueError(name)
                directory.mkdir(exist_ok=True)
                opts=torch.optim.AdamW(trainable.values(),lr=lr,weight_decay=.01,fused=True)
                scale=torch.amp.GradScaler("cuda",init_scale=1.0)
                progress={"updates":0,"rows":0,"loss_sum":0.0,"training_seconds":0.0}
                latest=directory/"latest.pt"
                receipt=directory/"receipt.json"
                if receipt.exists():
                    done=json.loads(receipt.read_text())
                    if done["manifest"]!=manifest or sha(directory/"adapter.pt")!=done["adapter_sha256"]:
                        raise ValueError(f"Completed stage {name} conflicts with its receipt")
                    saved=torch.load(directory/"adapter.pt",map_location="cpu",weights_only=True)
                    with torch.no_grad():
                        for key,p in trainable.items():
                            p.copy_(saved[key])
                    continue
                torch.manual_seed(42+rank)
                torch.cuda.manual_seed(42+rank)
                if latest.exists():
                    state=read_checkpoint(latest,manifest)
                    restore_checkpoint(state,trainable=trainable,optimizer=opts,scaler=scale)
                    progress=state["progress"]
                    torch.set_rng_state(state["rng_by_rank"][rank]["cpu"])
                    torch.cuda.set_rng_state(state["rng_by_rank"][rank]["cuda"],device=device)
                    del state
                print(f"Stage {name} rank {rank}: {progress['updates']}/{steps} updates",flush=True)
                ddp.train()
                for step in range(progress["updates"],steps):
                    start=perf_counter()
                    indices,count,real=ddp_batch(epoch,step,rank,2)
                    samples=[encode(frame.iloc[int(i)],bool(epoch.swaps[i])) for i in indices]
                    opts.param_groups[0]["lr"]=learning_rate(step,steps,lr,.05)
                    cpu_rng,cuda_rng=torch.get_rng_state(),torch.cuda.get_rng_state(device)
                    for retry in range(5):
                        loss_total=torch.zeros((),device=device)
                        opts.zero_grad(set_to_none=True)
                        for j,pack in enumerate(samples):
                            with (ddp.no_sync() if j+1<len(samples) else nullcontext()):
                                x=torch.tensor([pack.input_ids],device=device,dtype=torch.long)
                                y=torch.tensor([pack.label],device=device,dtype=torch.long)
                                loss=F.cross_entropy(ddp(x),y)
                                loss_total+=loss.detach()*real
                                scale.scale(loss*(2.0/count if real else 0.0)).backward()
                        if not torch.isfinite(loss_total):
                            raise FloatingPointError(f"Non-finite loss at stage {name}, update {step+1}")
                        scale.unscale_(opts)
                        prior=scale.get_scale()
                        if name=="A" and step<2:
                            stat={key: float((p.lora_b if step==0 else p.lora_a).weight.grad.float().norm())
                                  for key,p in model.projections}
                            if rank==0:
                                write_json(directory/f"gradient-{step+1}.json",stat)
                            if all(np.isfinite(x) for x in stat.values()) and min(stat.values())<=0:
                                raise ValueError("One or more LoRA projections did not receive loss gradients")
                        scale.step(opts)
                        scale.update()
                        if scale.get_scale()>=prior:
                            break
                        torch.set_rng_state(cpu_rng)
                        torch.cuda.set_rng_state(cuda_rng,device=device)
                    else:
                        raise FloatingPointError(f"Overflow persisted at stage {name}, update {step+1}")
                    dist.all_reduce(loss_total)
                    progress["updates"]=step+1
                    progress["rows"]+=count
                    progress["loss_sum"]+=float(loss_total)
                    progress["training_seconds"]+=perf_counter()-start
                    if rank==0 and (step<5 or (step+1)%16==0 or step+1==steps):
                        print(f"{name} {step+1}/{steps} loss={float(loss_total)/count:.6f} "
                              f"steps_seconds={perf_counter()-start:.2f} peak_GiB="
                              f"{torch.cuda.max_memory_reserved(device)/2**30:.2f}",flush=True)
                    if step==0 or (step+1)%32==0 or step+1==steps:
                        rng={"cpu":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state(device)}
                        states=[None,None]
                        dist.all_gather_object(states,rng)
                        if rank==0:
                            write_checkpoint(latest,manifest=manifest,progress=progress,trainable=trainable,
                                             optimizer=opts,scaler=scale,rng_by_rank=states)
                        dist.barrier()
                if rank==0:
                    out=directory/"adapter.pt"
                    atomic_write(out,lambda handle: torch.save({k:v.detach().cpu() for k,v in trainable.items()},handle))
                    write_json(receipt,{**progress,"manifest":manifest,"adapter_sha256":sha(out)})
                dist.barrier()
        else:
            from formal_score import score
            score(args,model,trainable,reference,encoder,validation,locked,device,rank)
    finally:
        dist.destroy_process_group()


def args_with_inputs(args):
    return argparse.Namespace(inputs=args.input)


def main():
    args=parse_args()
    if args.mode=="launch":
        from fcntl import flock, LOCK_EX, LOCK_NB
        args.output.mkdir(exist_ok=True,parents=True)
        with (args.output/".workflow.lock").open("ab") as lock:
            flock(lock,LOCK_EX|LOCK_NB)
            launch(args)
    else:
        runtime(args)


if __name__=="__main__":
    main()

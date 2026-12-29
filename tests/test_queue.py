"""The queue with a stand-in for Hugging Face: nothing done or running is started again, half-finished runs come first."""
import json, tempfile, time


class FakeApi:
    def __init__(self):
        self.d = {}
    def list_repo_files(self, *a, **k):
        return list(self.d)
    def upload_file(self, path_or_fileobj, path_in_repo, **k):
        self.d[path_in_repo] = path_or_fileobj.decode() if isinstance(path_or_fileobj, bytes) else open(path_or_fileobj).read()


def main():
    import huggingface_hub
    from rac.config import MODELS
    from rac.plan import PLAN, STALE, Board, pick, wanted
    assert len({(e["folder"], e["name"], e["steps"]) for e in PLAN}) == len(PLAN), "a run is listed twice"
    api, real = FakeApi(), huggingface_hub.hf_hub_download
    def get(repo, path, **k):
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False); f.write(api.d[path]); f.close()
        return f.name
    huggingface_hub.hf_hub_download = get
    try:
        B, runs = lambda: Board(api, "r"), wanted()
        name = lambda e: (e["folder"], e["name"], e["steps"])
        def done(e):
            for f in ("DONE", f"eval/step{e['steps']:04d}.jsonl.gz", "train_log.jsonl", "ckpt/adapter_model.safetensors"):
                api.d[f"{e['folder']}/{e['name']}/{f}"] = "x"
            api.d[f"{e['folder']}/{e['name']}/state.json"] = json.dumps(dict(step=e["steps"]))
        def beat(e, step, age=0, owner="z", stopped=False):
            api.d[f"{e['folder']}/{e['name']}/state.json"] = json.dumps(dict(step=step // 50 * 50))
            api.d[f"{e['folder']}/{e['name']}/heartbeat.json"] = json.dumps(dict(time=time.time() - age, step=step, owner=owner, stopped=stopped))
        for e in PLAN[:5]:
            done(e)
        a = pick(B(), runs, "me"); assert name(a) == name(PLAN[5])                 # done runs are skipped
        assert B().claim(a["folder"], a["name"], "s1", wait=0)
        b = pick(B(), runs, "s2"); assert name(b) == name(PLAN[6])                 # a claimed run is skipped by others
        beat(a, 130, age=600); assert name(pick(B(), runs, "s2")) == name(PLAN[6])  # alive elsewhere
        beat(a, 130, age=600, stopped=True); assert name(pick(B(), runs, "s2")) == name(a)   # stopped at the session limit: resume first
        beat(a, 130, age=STALE + 60); assert name(pick(B(), runs, "s2")) == name(a)          # dead session: resume
        beat(PLAN[9], 60, stopped=True); done(a); assert name(pick(B(), runs, "s2")) == name(PLAN[9])   # half-finished before new
        for e in PLAN:
            done(e)
            if e["steps"] == 600:
                del api.d[f"{e['folder']}/{e['name']}/eval/step0600.jsonl.gz"]
                api.d[f"{e['folder']}/{e['name']}/eval/step0300.jsonl.gz"] = "x"
                beat(e, 300, stopped=True)
        assert pick(B(), runs, "s2")["steps"] == 600                              # a finished 300-step run can still be extended
        e = PLAN[0]; api.d[f"{e['folder']}/{e['name']}/config.json"] = json.dumps(dict(model=MODELS["3b"]))
        assert B().state(e["folder"], e["name"], 300, model=MODELS["7b"])[0] == "blocked"
    finally:
        huggingface_hub.hf_hub_download = real
    print(f"queue test passed ({len(PLAN)} runs in the plan)")


if __name__ == "__main__":
    main()

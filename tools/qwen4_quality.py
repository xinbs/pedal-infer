"""Extra exact-answer checks outside the timed Qwen4 workload."""
import json

CASES = [
    ("zh", "只输出 JSON 数组。会议记录中，林悦负责采购，周哲负责设计，王强负责验收。随后林悦把采购交给杨凯。按照采购、设计、验收顺序，列出最终负责人姓名。", ["杨凯", "周哲", "王强"]),
    ("python", "Return only a JSON array of the final Python values [x,y,z]. x=[1,2]; y=x; z=x[:]; x.append(3); y[0]=8; z.reverse()", [[8,2,3],[8,2,3],[2,1]]),
    ("math", "仅输出整数。一箱 24 瓶饮料，买了 17 箱，送走 53 瓶，剩下的每 9 瓶装一个袋，至少需要几个袋子？", 40),
    ("logic", "Only return a JSON array of names in order. Four people finished a race. Bea was third. Cam was immediately before Dana. Alex was after Bea.", ["Cam","Dana","Bea","Alex"]),
    ("records", "Only return a JSON object mapping each id to the value with the highest revision for that id. Input triples (id,revision,value): (a,4,0),(c,1,8),(a,2,5),(b,2,3),(b,8,7),(c,3,-1).", {"a":0,"b":7,"c":-1}),
    ("code", "Return only a JSON array with the values emitted in this Python loop.\nfor i in range(1,9):\n    if i % 3 == 0: continue\n    print(i*i - 1)", [0,3,15,24,48,63]),
]


def check(session, base, model, request):
    results = {}
    for name, prompt, expected in CASES:
        response = request(session, base, model, prompt + ' Return only the raw JSON value, no Markdown or explanation.', True, 1536)
        try:
            value = json.loads(response["answer"])
        except ValueError:
            value = None
        results[name] = (response["finish_reason"] == "stop" and
                         json.dumps(value, sort_keys=True) == json.dumps(expected, sort_keys=True))
    return results

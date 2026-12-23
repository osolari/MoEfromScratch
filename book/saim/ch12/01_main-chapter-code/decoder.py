"""Inference-only scalar batched path. Both cache policies call this same code."""
from source import Trial, BIAS, T
from step_02_batch import group, combine


def plus(left, right):
    return [[x+y for x,y in zip(a,b,strict=True)] for a,b in zip(left,right,strict=True)]


class Decoder:
    def __init__(self, state, *, dispatch=combine):
        self.w, self.b = state
        self.base = Trial(BIAS,*state)

        self.dispatch = dispatch

    def push(self, x, state):
        if state.n >= T or len(x) != len(state.used):
            raise ValueError("Rebuild the window or check batch size")
        p = self.base
        token = [self.w["embed.token.weight"][j] for j in x]
        pos = self.w["embed.position.weight"][state.n]
        h = plus(token,[pos]*len(x))
        for layer in range(2):
            name = f"blocks.{layer}."
            norm = p.norm(name+"norm1",h)[0]
            qkv = p.linear(name+"attn.qkv",norm)[0]
            a = [state.attend(layer,i,row) for i,row in enumerate(qkv)]
            u = plus(h,p.linear(name+"attn.out",a)[0])
            z = p.norm(name+"norm2",u)[0]
            f = name+"ffn"
            if layer == 0:
                value = p.expert(f,z)[0]
            else:
                scores = p.linear(f+".router",z)[0]
                bins,routes = group(scores,self.b[layer],state.used)
                shared = p.expert(f+".shared.experts.0",z)[0]
                def bank(e, rows):
                    return p.expert(f+".bank."+str(e),rows)[0]
                value = self.dispatch(z,bins,shared,bank)
            h = plus(u,value)
        state.n += 1
        return p.linear("head",p.norm("norm",h)[0])[0],routes

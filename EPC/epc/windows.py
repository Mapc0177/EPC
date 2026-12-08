"""508-token windows, 254-token stride, exact source-line ownership."""
import collections
import math
from .source import official_token_map, code_lines

WINDOW = 508
STRIDE = 254

def token_windows(n,size=WINDOW,stride=STRIDE):
 if n<0 or size!=508 or stride!=254:raise ValueError('FROZEN_WINDOW_RULE_CHANGED')
 if n==0:return []
 out=[]
 for start in range(0,n,stride):
  end=min(start+size,n);out.append((start,end))
  if end==n:break
 return out


def line_window_owners(mapping,valid_lines,windows):
 owners=collections.defaultdict(list)
 for token,hits in enumerate(mapping):
  if len(hits)==1 and hits[0]+1 in valid_lines:owners[hits[0]+1].append(token)
 choices={};witness={}
 for line,positions in owners.items():
  ranked=[]
  for wi,(start,end) in enumerate(windows):
   inside=[i for i in positions if start<=i<end]
   if inside:ranked.append(((len(inside),min(inside[0]-start,end-1-inside[-1]),-wi),wi,inside))
  if not ranked:raise ValueError('ELIGIBLE_SOURCE_TOKEN_NOT_COVERED')
  key,wi,inside=max(ranked);choices[line]=wi;witness[line]={'window':wi,'token_count':key[0],'edge_distance':key[1],'global_first_token':inside[0],'global_last_token':inside[-1],'total_line_tokens':len(positions),'line_complete_in_selected_window':len(inside)==len(positions)}
 return choices,witness


def ordered_lines(scores):return sorted(scores,key=lambda k:(-scores[k],k))


def collapse_windows(plan,window_scores):
 scores={};witness={}
 for line,wi in plan['choices'].items():
  if wi not in window_scores or line not in window_scores[wi]:raise ValueError('SELECTED_WINDOW_LINE_SCORE_MISSING:'+str(line))
  v=float(window_scores[wi][line])
  if not math.isfinite(v):raise ValueError('NONFINITE_WINDOW_LINE_SCORE')
  scores[line]=v;witness[line]={**plan['witness'][line],'raw_line_logit':v}
 ranking=ordered_lines(scores);return {'native_top5':ranking[:5],'native_line_ranking':ranking,'visible_source_lines':sorted(scores),'native_raw_line_scores':[[line,scores[line]] for line in sorted(scores)],'line_window_sources':witness}


class NativeWindows:
    """Parameterised adapter for the unchanged ranking.extract interface."""
    def __init__(self, tokenizer, device="cuda:0"):
        self.tokenizer = tokenizer
        self.device = device

    def source_plan(self, code):
        tokens, mapping, _ = official_token_map(code, self.tokenizer)
        valid = set(code_lines(code))
        windows = token_windows(len(tokens))
        choices, witness = line_window_owners(mapping, valid, windows)
        return dict(tokens=tokens, mapping=mapping, windows=windows,
                    choices=choices, witness=witness, valid_lines=valid)

    def window_arrays(self, plan, number):
        if not plan["windows"] or not 0 <= number < len(plan["windows"]):
            raise ValueError("WINDOW_INDEX_OUT_OF_RANGE")
        start, end = plan["windows"][number]
        tokenizer = self.tokenizer
        ids = tokenizer.convert_tokens_to_ids(
            [tokenizer.cls_token, "<encoder-only>", tokenizer.sep_token]
            + plan["tokens"][start:end] + [tokenizer.sep_token])
        lines = [-1, -1, -1] + [
            hits[0] if len(hits) == 1 and hits[0] + 1 in plan["valid_lines"] else -1
            for hits in plan["mapping"][start:end]] + [-1]
        ids += [tokenizer.pad_token_id] * (512 - len(ids))
        lines += [-1] * (512 - len(lines))
        return ids, lines

    def gpu_window_batch(self, plan, number):
        import torch
        ids, lines = self.window_arrays(plan, number)
        size = max(i for i, value in enumerate(ids) if value != self.tokenizer.pad_token_id) + 1
        lines = lines[:size]
        length = max(lines) + 1
        if length < 1:
            return None
        return (torch.tensor([ids[:size]], device=self.device),
                torch.tensor([lines], device=self.device),
                torch.ones(1, length, device=self.device, dtype=torch.bool),
                torch.empty(0, 4, device=self.device, dtype=torch.long),
                torch.zeros(1, device=self.device, dtype=torch.bool))

    @staticmethod
    def collapse_windows(plan, scores):
        return collapse_windows(plan, scores)

"""Original classification, pair-order and weak line-supervision losses."""

def line_aux_loss(logits,valid,targets):
 """Average over supervised base functions; targets are 1-based physical lines."""
 import torch
 terms=[]
 for j,lines in enumerate(targets):
  if not lines:continue
  if len(set(lines))!=len(lines) or min(lines)<1 or max(lines)>logits.shape[1]:raise ValueError('TARGET_LINE_OUT_OF_RANGE_OR_DUPLICATE')
  ix=torch.tensor([n-1 for n in lines],dtype=torch.long,device=logits.device)
  if not bool(valid[j,ix].all()):raise ValueError('TARGET_WITHOUT_VISIBLE_VALID_MODEL_TOKENS')
  terms.append(torch.logsumexp(logits[j][valid[j]],dim=0)-torch.logsumexp(logits[j,ix],dim=0))
 return (torch.stack(terms).mean() if terms else logits.sum()*0),len(terms)


def effective_supervision_loss(out,labels,targets,active,base_n,den_base,den_pair,den_line,pair_weight=.25,line_weight=.1):
 import torch
 z=out['function_logits'];loss=torch.nn.functional.binary_cross_entropy_with_logits(z[:base_n],labels,reduction='sum')/den_base
 pair=z.sum()*0;line=z.sum()*0
 if active:
  before=torch.tensor([j for j,x in active],device=z.device);after=torch.arange(base_n,base_n+len(active),device=z.device);pair=torch.nn.functional.softplus(-(z[before]-z[after])).sum()/den_pair;loss=loss+pair_weight*pair
 if den_line:
  line,n=line_aux_loss(out['raw_line_logits'][:base_n],out['line_valid'][:base_n],targets);line=line*n/den_line;loss=loss+line_weight*line
 return loss,{'pair':pair,'line':line}


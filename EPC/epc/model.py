"""EGVE-EPC detector integrated in the original project.
Adapted from the supplied EPC head; all groups share one semantic architecture.
A: BCE only. B: BCE + verified training-pair order. C: B + trusted native edges.
No location/consistency loss; inference takes exactly one function per batch item.
"""
import torch
from torch import nn
from torch.nn import functional as F

class EGVE_EPC(nn.Module):
 def __init__(self,input_dim=768,hidden_dim=96,n_rel=4,dropout=0.):
  super().__init__();self.n_rel=n_rel
  self.proj=nn.Sequential(nn.Linear(input_dim,hidden_dim),nn.LayerNorm(hidden_dim),nn.GELU(),nn.Dropout(dropout))
  self.rel_weight=nn.Parameter(torch.empty(n_rel,hidden_dim,hidden_dim));nn.init.xavier_uniform_(self.rel_weight)
  self.graph_gate=nn.Linear(2*hidden_dim+2*n_rel,1);nn.init.constant_(self.graph_gate.bias,-4.)
  self.line_base=nn.Sequential(nn.LayerNorm(hidden_dim),nn.Linear(hidden_dim,1));self.line_graph=nn.Sequential(nn.LayerNorm(hidden_dim),nn.Linear(hidden_dim,1))
  self.function_head=nn.Sequential(nn.Linear(hidden_dim+3,hidden_dim//2),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden_dim//2,1));self.graph_strength=nn.Parameter(torch.tensor(-2.))

 @staticmethod
 def pool(line_logits,valid):
  """Per-function Top-min(3,valid_count); padded lines never enter statistics."""
  outputs=[]
  for z,mask in zip(line_logits,valid):
   selected=z[mask]
   if selected.numel()==0:raise ValueError('UNKNOWN_NO_VALID_EMBEDDED_SOURCE_LINE')
   top=selected.topk(min(3,selected.numel())).values
   outputs.append(torch.stack((top[0],top.mean(),torch.logsumexp(top,dim=0))))
  return torch.stack(outputs)

 def forward(self,token_embeddings,token_line_ids,line_valid,edges=None,graph_verified=None):
  if token_embeddings.ndim!=3 or token_line_ids.shape!=token_embeddings.shape[:2]:raise ValueError('TOKEN_SHAPE')
  B,T,_=token_embeddings.shape
  if line_valid.ndim!=2 or line_valid.shape[0]!=B or line_valid.shape[1]<1:raise ValueError('LINE_SHAPE')
  if token_line_ids.dtype not in (torch.int32,torch.int64):raise ValueError('LINE_IDS_MUST_BE_INTEGER')
  if line_valid.dtype!=torch.bool:raise ValueError('LINE_MASK_MUST_BE_BOOL')
  if not torch.isfinite(token_embeddings).all():raise ValueError('NONFINITE_EMBEDDINGS')
  L=line_valid.shape[1];device=token_embeddings.device;token_line_ids=token_line_ids.long();src=token_line_ids.clamp(0,L-1)
  token_valid=(token_line_ids>=0)&(token_line_ids<L)&line_valid.gather(1,src)
  projected=self.proj(token_embeddings);counts=torch.zeros(B,L,1,device=device,dtype=projected.dtype);sums=torch.zeros(B,L,projected.shape[-1],device=device,dtype=projected.dtype)
  sums.scatter_add_(1,src.unsqueeze(-1).expand(-1,-1,projected.shape[-1]),projected*token_valid.unsqueeze(-1));counts.scatter_add_(1,src.unsqueeze(-1),token_valid.unsqueeze(-1).to(projected.dtype))
  valid=line_valid&(counts.squeeze(-1)>0)
  if not valid.any(1).all():raise ValueError('UNKNOWN_NO_VALID_EMBEDDED_SOURCE_LINE')
  x=sums/counts.clamp(min=1);messages=torch.zeros_like(x);degrees=torch.zeros(B,L,self.n_rel*2,device=device,dtype=x.dtype);edge_count=torch.zeros(B,device=device,dtype=torch.long)
  if graph_verified is None:graph_verified=torch.zeros(B,device=device,dtype=torch.bool)
  if graph_verified.shape!=(B,) or graph_verified.dtype!=torch.bool:raise ValueError('GRAPH_VERIFIED_SHAPE_OR_DTYPE')
  if edges is not None and edges.numel():
   if edges.ndim!=2 or edges.shape[1]!=4 or edges.dtype not in (torch.int32,torch.int64):raise ValueError('EDGE_SHAPE_OR_DTYPE')
   b,a,z,t=edges.long().unbind(1)
   legal=(b>=0)&(b<B)&(a>=0)&(a<L)&(z>=0)&(z<L)&(t>=0)&(t<self.n_rel)
   if not legal.all():raise ValueError('EDGE_OUTSIDE_BOUNDS')
   use=graph_verified[b]&valid[b,a]&valid[b,z];b,a,z,t=b[use],a[use],z[use],t[use]
   if b.numel():
    # Deduplicate native witnesses; multiplicity cannot manufacture evidence.
    e=torch.unique(torch.stack((b,a,z,t),1),dim=0);b,a,z,t=e.unbind(1)
    msg=torch.bmm(x[b,a].unsqueeze(1),self.rel_weight[t]).squeeze(1);messages.view(B*L,-1).index_add_(0,b*L+z,msg)
    indegree=torch.zeros(B*L,1,device=device,dtype=x.dtype);indegree.index_add_(0,b*L+z,torch.ones_like(b,dtype=x.dtype).unsqueeze(-1));messages=messages/indegree.view(B,L,1).clamp(min=1)
    deg=degrees.view(B*L,self.n_rel*2);deg.index_put_((b*L+z,t),torch.ones_like(t,dtype=x.dtype),accumulate=True);deg.index_put_((b*L+a,t+self.n_rel),torch.ones_like(t,dtype=x.dtype),accumulate=True);edge_count.index_add_(0,b,torch.ones_like(b))
  trusted=graph_verified&(edge_count>0);connected=(degrees.sum(-1)>0)&valid
  gate=torch.sigmoid(self.graph_gate(torch.cat((x,messages,torch.log1p(degrees)),-1)))
  delta=(gate*torch.tanh(self.line_graph(messages))).squeeze(-1)*trusted[:,None].to(x.dtype)*connected.to(x.dtype)*torch.sigmoid(self.graph_strength)
  raw=self.line_base(x).squeeze(-1);scores=raw+delta
  context=(projected*token_valid.unsqueeze(-1)).sum(1)/token_valid.sum(1,keepdim=True).clamp(min=1)
  sem=self.function_head(torch.cat((context,self.pool(raw,valid)),1)).squeeze(-1)
  augmented=self.function_head(torch.cat((context,self.pool(scores,valid)),1)).squeeze(-1)
  function_logits=torch.where(trusted,augmented,sem)
  return {'function_logits':function_logits,'semantic_function_logits':sem,'line_logits':scores.masked_fill(~valid,-1e5),'raw_line_logits':raw,'line_valid':valid,'graph_delta':delta,'eligible_edge_count':edge_count,'graph_used':trusted,'graph_degree':degrees,'graph_gate':gate.squeeze(-1)}

def egve_loss(outputs,labels,group='A',pair_before_after=None,pair_weight=.25):
 """Classification BCE and ONLY the requested additional pair-order loss."""
 if group not in ('A','B','C'):raise ValueError('UNKNOWN_GROUP')
 z=outputs['function_logits'];y=labels.to(z.dtype)
 if y.shape!=z.shape or not ((y==0)|(y==1)).all():raise ValueError('BINARY_LABELS_REQUIRED')
 detection=F.binary_cross_entropy_with_logits(z,y);losses={'detection':detection};total=detection
 if group in ('B','C'):
  if pair_before_after is None or not pair_before_after.numel():raise ValueError('NO_ELIGIBLE_TRAINING_PAIR')
  if pair_before_after.ndim!=2 or pair_before_after.shape[1]!=2:raise ValueError('PAIR_SHAPE')
  pairs=pair_before_after.long()
  if not ((pairs>=0)&(pairs<len(z))).all() or not (pairs[:,0]!=pairs[:,1]).all():raise ValueError('PAIR_BOUNDS')
  if not ((y[pairs[:,0]]==1)&(y[pairs[:,1]]==0)).all():raise ValueError('PAIR_DIRECTION_LABEL_CONFLICT')
  pair=F.softplus(-(z[pairs[:,0]]-z[pairs[:,1]])).mean();losses['pair_order']=pair;total=total+pair_weight*pair
 losses['total']=total;return losses

class EPCEncoderAdaptation(nn.Module):
 """Real native encoder forward; depth2/4 remain compatible, depth12 also trains embeddings.
 Encoder dropout remains disabled as in the frozen A control. eval() does not
 disable autograd. No final-layer cache may be supplied to this interface.
 """
 def __init__(self,encoder,head_type='MIL',seed=20261122,trainable_depth=2,encoder_dropout=False,attention_mode='codebert'):
  super().__init__()
  if len(encoder.encoder.layer)!=12:raise ValueError('REQUIRES_12_LAYER_CODEBERT')
  torch.manual_seed(seed);self.head_type=head_type
  if trainable_depth not in (2,4,12):raise ValueError('TRAINABLE_DEPTH_MUST_BE_2_4_OR_12')
  if attention_mode not in ('codebert','unixcoder_encoder_only'):raise ValueError('UNKNOWN_ENCODER_ATTENTION_CONTRACT')
  self.encoder_dropout=bool(encoder_dropout);self.attention_mode=attention_mode
  self.trainable_depth=trainable_depth;self.prefix_boundary=12-trainable_depth
  self.head=EGVE_EPC(dropout=0.) if head_type in ('MIL','MIL_CLS') else nn.Sequential(nn.Linear(768,768),nn.Tanh(),nn.Linear(768,1))
  if head_type=='MIL_CLS':
   self.cls_residual=nn.Linear(768,1);nn.init.zeros_(self.cls_residual.weight);nn.init.zeros_(self.cls_residual.bias);self.cls_residual_gate=nn.Parameter(torch.tensor(-2.))
  self.encoder=encoder
  for p in encoder.parameters():p.requires_grad_(False)
  if self.trainable_depth==12:
   for p in encoder.embeddings.parameters():p.requires_grad_(True)
  for layer in encoder.encoder.layer[-self.trainable_depth:]:
   for p in layer.parameters():p.requires_grad_(True)
  self.encoder.eval()
 def train(self,mode=True):
  super().train(mode);self.encoder.train(mode and self.encoder_dropout);return self
 def frozen_prefix(self,input_ids):
  if self.prefix_boundary==0:raise ValueError('FULL_ENCODER_CANNOT_USE_FROZEN_PREFIX')
  if self.encoder.training:raise ValueError('FROZEN_PREFIX_REQUIRES_DROPOUT_DISABLED')
  with torch.no_grad():
   hidden=self.encoder.embeddings(input_ids=input_ids)
   mask=self.encoder.get_extended_attention_mask(input_ids.ne(1),input_ids.shape,input_ids.device)
   for layer in self.encoder.encoder.layer[:self.prefix_boundary]:hidden=layer(hidden,attention_mask=mask)[0]
  return hidden
 def forward(self,input_ids,token_line_ids,line_valid,edges=None,graph_verified=None,prefix_hidden=None):
  attention=input_ids.ne(1)
  if self.attention_mode=='unixcoder_encoder_only':attention=attention.unsqueeze(1)*attention.unsqueeze(2)
  if prefix_hidden is None:hidden=self.encoder(input_ids=input_ids,attention_mask=attention).last_hidden_state
  else:
   if self.prefix_boundary==0:raise ValueError('FULL_ENCODER_CANNOT_USE_FROZEN_PREFIX')
   if self.encoder.training:raise ValueError('FROZEN_PREFIX_REQUIRES_DROPOUT_DISABLED')
   if prefix_hidden.shape!=(*input_ids.shape,768) or prefix_hidden.dtype!=torch.float32 or prefix_hidden.requires_grad:raise ValueError('PREFIX_LAYER10_FP32_SHAPE_OR_GRAD_CONTRACT')
   hidden=prefix_hidden;mask=self.encoder.get_extended_attention_mask(attention,input_ids.shape,input_ids.device)
   # Never cache final-layer outputs: these two layers run and backpropagate on every optimizer step.
   for layer in self.encoder.encoder.layer[-self.trainable_depth:]:hidden=layer(hidden,attention_mask=mask)[0]
  if self.head_type in ('MIL','MIL_CLS'):
   result=self.head(hidden,token_line_ids,line_valid,edges,graph_verified)
   if self.head_type=='MIL_CLS':
    result['mil_function_logits']=result['function_logits'];result['cls_function_residual']=self.cls_residual(hidden[:,0]).squeeze(-1)*self.cls_residual_gate.sigmoid();result['function_logits']=result['function_logits']+result['cls_function_residual']
   return result
  z=self.head(hidden[:,0]).squeeze(-1)
  return {'function_logits':z,'graph_used':torch.zeros(len(z),dtype=torch.bool,device=z.device),'eligible_edge_count':torch.zeros(len(z),dtype=torch.long,device=z.device)}
 def parameter_groups(self,encoder_lr=2e-5,head_lr=.001):
  return [{'params':[p for p in self.encoder.parameters() if p.requires_grad],'lr':encoder_lr,'name':'encoder_embeddings_and_all12_layers' if self.prefix_boundary==0 else 'last_two_encoder_layers'},{'params':list(self.head.parameters()),'lr':head_lr,'name':self.head_type+'_head'}]
 def adapted_state(self):
  return {k:v for k,v in self.state_dict().items() if k.startswith(('head.','cls_residual')) or (self.prefix_boundary==0 and k.startswith('encoder.embeddings.')) or any(k.startswith('encoder.encoder.layer.'+str(i)+'.') for i in range(self.prefix_boundary,12))}
 def load_adapted(self,state):
  if set(state)!=set(self.adapted_state()):raise ValueError('ADAPTED_PARAMETER_KEYS_CHANGED')
  self.load_state_dict(state,strict=False)

def auxiliary_pair_loss(before_logits,after_logits):
 """An unlabeled repair AFTER is used only for order, never independent BCE."""
 if before_logits.shape!=after_logits.shape or before_logits.numel()==0:raise ValueError('AUXILIARY_PAIR_SHAPE')
 return F.softplus(-(before_logits-after_logits)).mean()

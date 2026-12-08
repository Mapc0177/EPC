"""Byte-exact BPE mapping and physical C/C++ source lines."""
import hashlib
import re

C_TOKEN = re.compile(r'''L?"(?:\\.|[^"\\])*"|L?'(?:\\.|[^'\\])*'|[A-Za-z_]\w*|\d+|->|<=|>=|==|!=|&&|\|\||\+\+|--|\+=|-=|\*=|/=|[^\s]''')


COMMENTS = re.compile(r'''/\*.*?\*/|//[^\n]*|L?"(?:\\.|[^"\\])*"|L?'(?:\\.|[^'\\])*' ''', re.S | re.X)


def uncomment(text):
    return COMMENTS.sub(lambda m: ''.join('\n' if c == '\n' else ' ' for c in m[0])
                        if m[0].startswith(('/*', '//')) else m[0], text)


def c_tokens(text):
    return C_TOKEN.findall(uncomment(text))


def official_token_map(code,tokenizer):
 """Exact native BPE spans, including whitespace consumed by declared AddedToken.
 Never edit source or tokens; only consume whitespace when tokenizer metadata
 explicitly declares lstrip/rstrip. All other byte mismatches remain errors.
 """
 tokens=tokenizer.tokenize(code);pieces=[bytes(tokenizer.byte_decoder[c] for c in token) for token in tokens];raw=code.encode();special={str(v):v for v in tokenizer.special_tokens_map_extended.values() if not isinstance(v,list)};position=0;line=0;mapping=[];events=[];reconstructed=[]
 def whitespace_end(at):
  end=at
  while end<len(raw):
   char=None;size=0
   for n in range(1,5):
    try:
     text=raw[end:end+n].decode('utf-8')
     if len(text)==1:char=text;size=n;break
    except UnicodeDecodeError:pass
   if char is None or not char.isspace():break
   end+=size
  return end
 def consume_whitespace(kind,token):
  nonlocal position,line
  end=whitespace_end(position)
  if end>position:
   chunk=raw[position:end];assert chunk.decode().isspace();events.append({'token':token,'declared_behavior':kind,'source_byte_start':position,'source_byte_end':end,'whitespace_hex':chunk.hex(),'span_SHA256':hashlib.sha256(chunk).hexdigest()});reconstructed.append(chunk);line+=chunk.count(b'\n');position=end
 for token,piece in zip(tokens,pieces):
  attr=special.get(token)
  if attr is not None and getattr(attr,'lstrip',False):consume_whitespace('lstrip',token)
  if not raw.startswith(piece,position):raise ValueError('NATIVE_BPE_NONWHITESPACE_BYTE_MISMATCH_AT_'+str(position))
  hits=set()
  for byte in piece:
   if byte not in b' \r\n\t\f\v':hits.add(line)
   if byte==10:line+=1
  mapping.append(sorted(hits));reconstructed.append(piece);position+=len(piece)
  if attr is not None and getattr(attr,'rstrip',False):consume_whitespace('rstrip',token)
 if position!=len(raw) or b''.join(reconstructed)!=raw:raise ValueError('NATIVE_BPE_SOURCE_COVERAGE_MISMATCH')
 return tokens,mapping,events


def code_lines(code):
    return [i for i, line in enumerate(uncomment(code).splitlines(), 1) if c_tokens(line)]

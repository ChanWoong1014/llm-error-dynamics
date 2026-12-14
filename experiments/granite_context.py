"""Render the literal date used in an IBM Granite system message.

The default chat template calls strftime_now. A later day otherwise changes
the prefix even when every user token is the same. Never touch the host clock.
"""
import hashlib

EARLIER='December 13, 2026'
LATER='December 14, 2026'
EXPRESSION="strftime_now('%B %d, %Y')"

def freeze(tokenizer,day):
    if day not in (EARLIER,LATER):raise ValueError(day)
    source=getattr(tokenizer,'_granite_source',tokenizer.chat_template)
    if not isinstance(source,str) or source.count(EXPRESSION)!=1:
        raise ValueError('Unrecognized Granite date template')
    tokenizer._granite_source=source
    text=source.replace(EXPRESSION,repr(day))
    if 'strftime_now' in text:raise ValueError('Additional clock calls in template')
    tokenizer.chat_template=text
    prefix=tokenizer.apply_chat_template([dict(role='user',content='Check')],tokenize=False,add_generation_prompt=True)
    if "Today's Date: "+day+'.' not in prefix:raise ValueError('Date not present in rendered template')
    return hashlib.sha256(text.encode()).hexdigest()

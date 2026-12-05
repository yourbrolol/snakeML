If your goal is to eventually support modern deep learning (CNNs, Transformers, diffusion, etc.), then your `Array` should be the **one fundamental N-dimensional array type**. Everything else—vectors, matrices, tensors—is just different shapes.

I'd organize the API into categories.

---

# 1. Construction

```python
Array(data)
Array.zeros(shape)
Array.ones(shape)
Array.full(shape, value)
Array.empty(shape)

Array.arange(...)
Array.linspace(...)
Array.eye(n)
Array.identity(n)

Array.random(...)
Array.randn(...)
Array.randint(...)

Array.from_numpy(...)
Array.copy()
```

---

# 2. Basic properties

```python
shape
ndim
size
dtype

strides          # optional initially
T                # transpose shortcut
```

---

# 3. Indexing

```python
a[3]

a[2, 5]

a[:, 3]

a[..., 2]

a[1:5]

a[[1,4,8]]

a[mask]

a.item()

a.tolist()
```

---

# 4. Shape manipulation

These become *extremely* important later.

```python
reshape()

flatten()

ravel()

squeeze()

unsqueeze()

expand_dims()

transpose()

permute()

swapaxes()

moveaxis()

broadcast_to()

repeat()

tile()

flip()

roll()

pad()
```

---

# 5. Joining / splitting

```python
concatenate()

stack()

vstack()

hstack()

split()

array_split()

chunk()

unbind()
```

---

# 6. Arithmetic

```python
+

-

*

/

//

%

**

neg()

abs()
```

Operator overloads:

```python
a + b
a - b
a * b
a / b
```

---

# 7. Comparisons

```python
==

!=

<

>

<=

>=
```

Return boolean arrays.

---

# 8. Logical

```python
logical_and()

logical_or()

logical_not()

logical_xor()

all()

any()
```

---

# 9. Reductions

These are used constantly.

```python
sum()

mean()

std()

var()

prod()

min()

max()

argmin()

argmax()

count_nonzero()

norm()
```

Support

```python
axis=

keepdims=
```

---

# 10. Linear algebra

Absolutely required.

```python
matmul()

dot()

outer()

inner()

tensordot()

einsum()      # eventually

trace()

diag()

diagonal()

inverse()

det()

pinv()

solve()

svd()

qr()

eig()

eigh()

cholesky()

cross()
```

---

# 11. Math

```python
exp()

log()

log2()

log10()

sqrt()

square()

pow()

sin()

cos()

tan()

asin()

acos()

atan()

atan2()

sinh()

cosh()

tanh()

floor()

ceil()

round()

clip()

sign()
```

---

# 12. Broadcasting helpers

```python
broadcast()

broadcast_shapes()

broadcast_arrays()
```

---

# 13. Utility

```python
astype()

clone()

copy()

fill()

where()

take()

put()

gather()

scatter()

masked_fill()

unique()

sort()

argsort()

searchsorted()
```

---

# 14. Random helpers

```python
shuffle()

permutation()

choice()
```

---

# 15. ML-specific helpers

These become useful surprisingly early.

```python
softmax()

log_softmax()

one_hot()

topk()

masked_select()

triu()

tril()

meshgrid()
```

---

# 16. Serialization

```python
save()

load()

tofile()

fromfile()
```

---

# 17. Python protocol

```python
len()

iter()

repr()

str()

bool()

hash()      # maybe disabled

contains
```

Operator overloads:

```python
@

+=

-=

*=

/=

**

[]

in
```

---

# 18. Performance

Eventually:

```python
contiguous()

is_contiguous()

view()

view_as()

as_strided()
```

These matter once you stop copying memory everywhere.

---

# 19. Device (future)

Even if SnakeML is CPU-only today, leaving room for this is worthwhile.

```python
cpu()

cuda()

device

to(device)

pin_memory()
```

---

# 20. Autograd helpers

If your `Array` is also the autograd tensor:

```python
requires_grad

grad

backward()

detach()

zero_grad()
```

---

# Minimum viable set for a Transformer

Since your next goal is implementing transformers, you don't need all of the above immediately. A practical "must-have" set is:

* Construction: `zeros`, `ones`, `randn`, `full`
* Shape: `reshape`, `transpose`/`permute`, `unsqueeze`, `squeeze`
* Indexing: slices, integer indexing, boolean indexing
* Arithmetic: `+`, `-`, `*`, `/`, `**`
* Broadcasting
* Reductions: `sum`, `mean`, `max`, `argmax`
* Linear algebra: `matmul`, `dot`, `tensordot`
* Math: `exp`, `log`, `sqrt`, `clip`
* Joining: `stack`, `concatenate`, `split`
* Utilities: `where`, `astype`, `copy`
* ML helpers: `softmax`, `triu` (for causal masks)

That subset is enough to build embeddings, layer normalization, multi-head attention, feed-forward networks, and the rest of a GPT-style transformer. Beyond that, you can expand the API incrementally as you add more advanced models and functionality.

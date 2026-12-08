"""
    TransposedFilter(f)

Lazy transpose of the filter `f`, created with `f'`. Calling it applies the transpose of the filter:
for y = f(x) and a function J(y), the chain rule through the filter is dJ/dx = f'(dJ/dy).

```julia
xPhys = density_filter(x)
dcdx = density_filter'(dcdxPhys)
```
"""
struct TransposedFilter{F}
    parent::F
end
Base.adjoint(t::TransposedFilter) = t.parent

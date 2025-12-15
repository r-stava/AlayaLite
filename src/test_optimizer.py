from alayalite.optimizer import QueryOptimizer

opt = QueryOptimizer()

tests = [500, 5000, 100000]

for ctx in tests:
    plan = opt.choose_plan(context_len=ctx, topk=16)
    print(f"context={ctx} → plan={plan}")

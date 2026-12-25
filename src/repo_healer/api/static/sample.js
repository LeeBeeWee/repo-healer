// An illustrative, offline replay. Never submitted, persisted or counted as a repair.
const patch = [
  "diff --git a/src/cart.py b/src/cart.py",
  "--- a/src/cart.py",
  "+++ b/src/cart.py",
  "@@ -14,7 +14,7 @@ class CartItem:",
  " ",
  "     def subtotal(self):",
  "         price = self.unit_price",
  "-        return price + self.quantity",
  "+        return price * self.quantity",
  " ",
  "     def is_empty(self):",
  "         return self.quantity == 0",
  "",
].join("\n");
const tool = (tool_name,args,output) => ({
  type:"tool",tool_name,arguments:JSON.stringify(args),output:JSON.stringify(output)
});
const model = (summary, prompt, completion, hits, strong=false) => ({
  type:"llm",model:strong ? "deepseek-reasoner" : "deepseek-chat",summary,
  usage:{prompt_tokens:prompt,completion_tokens:completion,cache_hit_tokens:hits,total_tokens:prompt+completion,
    cost_cny:(hits*0.2+(prompt-hits)*2+completion*3)/1e6}
});
const sandbox = (exit_code,output) => ({type:"sandbox",exit_code,duration_ms:exit_code?486:621,output});
const timeline = [
  {type:"phase",phase:"locate"},
  tool("hybrid_search",{query:"CartItem subtotal quantity",mode:"hybrid_rrf",top_k:8},
    [{file_path:"src/cart.py",matched_symbols:["CartItem.subtotal"]}]),
  tool("read_file_range",{path:"src/cart.py",start_line:15,end_line:17},
    "15 | def subtotal(self):\n16 |     price = self.unit_price\n17 |     return price + self.quantity"),
  model("CartItem.subtotal() 将单价与数量相加，导致多件商品的小计计算错误。",3280,248,2360),
  {type:"phase",phase:"reproduce"},
  model("用单价 12 元、数量 3 的商品验证小计是否等于 36 元。",4120,362,2920),
  tool("create_repro_test",{path:"test_subtotal.py",content:"from src.cart import CartItem\n\ndef test_subtotal():\n    assert CartItem(12, 3).subtotal() == 36"},{ok:true}),
  sandbox(1,"$ pytest -q test_subtotal.py\nE   assert 15 == 36\nFAILED test_subtotal.py::test_subtotal\n1 failed in 0.32s"),
  {type:"phase",phase:"patch"},
  model("保留现有接口，使用单价乘以商品数量。",5440,638,3980,true),
  tool("apply_search_replace",{path:"src/cart.py",search_block:"return price + self.quantity",replace_block:"return price * self.quantity"},{ok:true,syntax_valid:true,match_mode:"exact"}),
  {type:"diff",patch_diff:patch},
  {type:"phase",phase:"verify"},
  sandbox(0,"$ pytest -q test_subtotal.py\n1 passed in 0.15s"),
  sandbox(0,"$ pytest -q tests\n18 passed in 0.41s"),
  {type:"finished",status:"succeeded",patch_diff:patch}
];
export function sample() {
  const start = new Date().setHours(14,32,10,0);
  let steps=0, phase;
  const events = timeline.map((event,i)=>{
    if (event.type==="phase") { steps++; phase=event.phase; }
    return {...event,id:i+1,phase,steps,time_ms:start+i*1200};
  });
  return {run:{run_id:"sample",issue:"购物车中多件商品的小计计算错误",status:"succeeded",
    start_time_ns:start*1e6,end_time_ns:events.at(-1).time_ms*1e6},events,patch_diff:patch};
}

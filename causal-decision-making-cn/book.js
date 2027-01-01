var PARTS = ["入门与总览", "动机示例", "预备知识", "因果结构学习（CSL）", "因果效应学习（CEL）", "因果策略学习（CPL）· 范式 1：单阶段", "因果策略学习（CPL）· 范式 2：离线 RL 与 OPE", "因果策略学习（CPL）· 范式 3：多阶段 DTR", "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "因果策略学习（CPL）· 范式 5：马尔可夫在线 RL", "因果策略学习（CPL）· 范式 6：非马尔可夫在线 RL", "案例研究"];
var CHAPTERS = [{"i": 0, "title": "简介", "part": "入门与总览", "file": "ch00.html"}, {"i": 1, "title": "总览", "part": "入门与总览", "file": "ch01.html"}, {"i": 2, "title": "因果结构学习（CSL）", "part": "动机示例", "file": "ch02.html"}, {"i": 3, "title": "因果效应学习（CEL）", "part": "动机示例", "file": "ch03.html"}, {"i": 4, "title": "因果策略学习（CPL）", "part": "动机示例", "file": "ch04.html"}, {"i": 5, "title": "因果推断预备知识", "part": "预备知识", "file": "ch05.html"}, {"i": 6, "title": "因果图基础", "part": "因果结构学习（CSL）", "file": "ch06.html"}, {"i": 7, "title": "因果发现", "part": "因果结构学习（CSL）", "file": "ch07.html"}, {"i": 8, "title": "基于检验的学习方法", "part": "因果结构学习（CSL）", "file": "ch08.html"}, {"i": 9, "title": "基于函数的学习方法", "part": "因果结构学习（CSL）", "file": "ch09.html"}, {"i": 10, "title": "基于分数的学习方法", "part": "因果结构学习（CSL）", "file": "ch10.html"}, {"i": 11, "title": "因果中介分析", "part": "因果结构学习（CSL）", "file": "ch11.html"}, {"i": 12, "title": "**单阶段——范式 1**", "part": "因果效应学习（CEL）", "file": "ch12.html"}, {"i": 13, "title": "平均处理效应（ATE）估计", "part": "因果效应学习（CEL）", "file": "ch13.html"}, {"i": 14, "title": "异质性处理效应（HTE）估计", "part": "因果效应学习（CEL）", "file": "ch14.html"}, {"i": 15, "title": "**1. S-learner**", "part": "因果效应学习（CEL）", "file": "ch15.html"}, {"i": 16, "title": "**2. T-learner**", "part": "因果效应学习（CEL）", "file": "ch16.html"}, {"i": 17, "title": "**3. X-learner**", "part": "因果效应学习（CEL）", "file": "ch17.html"}, {"i": 18, "title": "**4. R-learner**", "part": "因果效应学习（CEL）", "file": "ch18.html"}, {"i": 19, "title": "**5. DR-learner**", "part": "因果效应学习（CEL）", "file": "ch19.html"}, {"i": 20, "title": "**6. Lp-R-learner**", "part": "因果效应学习（CEL）", "file": "ch20.html"}, {"i": 21, "title": "**7. 广义随机森林（GRF）**", "part": "因果效应学习（CEL）", "file": "ch21.html"}, {"i": 22, "title": "**8. Dragon Net**", "part": "因果效应学习（CEL）", "file": "ch22.html"}, {"i": 23, "title": "中介分析", "part": "因果效应学习（CEL）", "file": "ch23.html"}, {"i": 24, "title": "马尔可夫决策过程——范式 2", "part": "因果效应学习（CEL）", "file": "ch24.html"}, {"i": 25, "title": "面板数据——范式 3", "part": "因果效应学习（CEL）", "file": "ch25.html"}, {"i": 26, "title": "**双重差分（Difference in Difference）**", "part": "因果效应学习（CEL）", "file": "ch26.html"}, {"i": 27, "title": "**合成控制（Synthetic Control）**", "part": "因果效应学习（CEL）", "file": "ch27.html"}, {"i": 28, "title": "单阶段", "part": "因果策略学习（CPL）· 范式 1：单阶段", "file": "ch28.html"}, {"i": 29, "title": "离散动作空间", "part": "因果策略学习（CPL）· 范式 1：单阶段", "file": "ch29.html"}, {"i": 30, "title": "Q-Learning", "part": "因果策略学习（CPL）· 范式 1：单阶段", "file": "ch30.html"}, {"i": 31, "title": "A-Learning", "part": "因果策略学习（CPL）· 范式 1：单阶段", "file": "ch31.html"}, {"i": 32, "title": "结果加权学习（Outcome Weighted Learning）", "part": "因果策略学习（CPL）· 范式 1：单阶段", "file": "ch32.html"}, {"i": 33, "title": "分位数最优治疗方案", "part": "因果策略学习（CPL）· 范式 1：单阶段", "file": "ch33.html"}, {"i": 34, "title": "连续动作空间", "part": "因果策略学习（CPL）· 范式 1：单阶段", "file": "ch34.html"}, {"i": 35, "title": "面向连续动作的 Deep Jump Learner", "part": "因果策略学习（CPL）· 范式 1：单阶段", "file": "ch35.html"}, {"i": 36, "title": "预备知识：MDP 中的离线策略评估与优化", "part": "因果策略学习（CPL）· 范式 2：离线 RL 与 OPE", "file": "ch36.html"}, {"i": 37, "title": "策略评估——价值估计", "part": "因果策略学习（CPL）· 范式 2：离线 RL 与 OPE", "file": "ch37.html"}, {"i": 38, "title": "Fitted-Q 评估（FQE）", "part": "因果策略学习（CPL）· 范式 2：离线 RL 与 OPE", "file": "ch38.html"}, {"i": 39, "title": "无限时域策略评估的重要性采样", "part": "因果策略学习（CPL）· 范式 2：离线 RL 与 OPE", "file": "ch39.html"}, {"i": 40, "title": "无限时域策略评估的双重稳健估计", "part": "因果策略学习（CPL）· 范式 2：离线 RL 与 OPE", "file": "ch40.html"}, {"i": 41, "title": "深度去偏离线策略评估", "part": "因果策略学习（CPL）· 范式 2：离线 RL 与 OPE", "file": "ch41.html"}, {"i": 42, "title": "强化学习中的动态中介分析", "part": "因果策略学习（CPL）· 范式 2：离线 RL 与 OPE", "file": "ch42.html"}, {"i": 43, "title": "策略优化", "part": "因果策略学习（CPL）· 范式 2：离线 RL 与 OPE", "file": "ch43.html"}, {"i": 44, "title": "Fitted-Q 迭代（FQI）", "part": "因果策略学习（CPL）· 范式 2：离线 RL 与 OPE", "file": "ch44.html"}, {"i": 45, "title": "多阶段动态治疗方案（DTR）", "part": "因果策略学习（CPL）· 范式 3：多阶段 DTR", "file": "ch45.html"}, {"i": 46, "title": "Q-Learning", "part": "因果策略学习（CPL）· 范式 3：多阶段 DTR", "file": "ch46.html"}, {"i": 47, "title": "A-Learning", "part": "因果策略学习（CPL）· 范式 3：多阶段 DTR", "file": "ch47.html"}, {"i": 48, "title": "概述：老虎机算法", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch48.html"}, {"i": 49, "title": "多臂老虎机（MAB）", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch49.html"}, {"i": 50, "title": "$\\epsilon$-Greedy", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch50.html"}, {"i": 51, "title": "UCB", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch51.html"}, {"i": 52, "title": "Thompson 采样（TS）", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch52.html"}, {"i": 53, "title": "上下文老虎机（Contextual Bandits）", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch53.html"}, {"i": 54, "title": "LinUCB", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch54.html"}, {"i": 55, "title": "LinTS", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch55.html"}, {"i": 56, "title": "元老虎机（Meta Bandits）", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch56.html"}, {"i": 57, "title": "Meta Thompson Sampling", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch57.html"}, {"i": 58, "title": "多任务 Thompson 采样（MTTS）", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch58.html"}, {"i": 59, "title": "结构化老虎机（列表推荐）", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch59.html"}, {"i": 60, "title": "在线学习排序（级联老虎机）", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch60.html"}, {"i": 61, "title": "TS_Cascade", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch61.html"}, {"i": 62, "title": "CascadeLinTS", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch62.html"}, {"i": 63, "title": "MTSS_Cascade", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch63.html"}, {"i": 64, "title": "在线组合优化（组合半老虎机）", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch64.html"}, {"i": 65, "title": "CombTS", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch65.html"}, {"i": 66, "title": "CombLinTS", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch66.html"}, {"i": 67, "title": "MTSS_Comb", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch67.html"}, {"i": 68, "title": "动态品类优化（多项 Logit 老虎机）", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch68.html"}, {"i": 69, "title": "TS_MNL", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch69.html"}, {"i": 70, "title": "TS_Contextual_MNL", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch70.html"}, {"i": 71, "title": "MTSS_MNL", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch71.html"}, {"i": 72, "title": "在线策略评估", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch72.html"}, {"i": 73, "title": "直接在线策略评估器", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch73.html"}, {"i": 74, "title": "逆概率加权在线策略评估器", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch74.html"}, {"i": 75, "title": "双重稳健在线策略评估器", "part": "因果策略学习（CPL）· 范式 4：老虎机与在线评估", "file": "ch75.html"}, {"i": 76, "title": "马尔可夫环境中的在线策略学习与评估", "part": "因果策略学习（CPL）· 范式 5：马尔可夫在线 RL", "file": "ch76.html"}, {"i": 77, "title": "非马尔可夫环境中的在线策略学习", "part": "因果策略学习（CPL）· 范式 6：非马尔可夫在线 RL", "file": "ch77.html"}, {"i": 78, "title": "MIMIC-III", "part": "案例研究", "file": "ch78.html"}, {"i": 79, "title": "MIMIC-III Demo-Ver2", "part": "案例研究", "file": "ch79.html"}, {"i": 80, "title": "MIMIC III（单阶段）", "part": "案例研究", "file": "ch80.html"}, {"i": 81, "title": "MIMIC III（三阶段）", "part": "案例研究", "file": "ch81.html"}, {"i": 82, "title": "MIMIC III（无限时域）", "part": "案例研究", "file": "ch82.html"}, {"i": 83, "title": "MovieLens", "part": "案例研究", "file": "ch83.html"}];

function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');}

function buildToc(cur){
  var nav = document.getElementById('toc');
  if(!nav) return;
  var html = '';
  var lastPart = null;
  CHAPTERS.forEach(function(c){
    if(c.part !== lastPart){
      html += '<div class="part">' + esc(c.part) + '</div>';
      lastPart = c.part;
    }
    html += '<a class="toc-item' + (cur === c.i ? ' active' : '') + '" href="' + c.file + '" data-title="' + esc(c.title.toLowerCase()) + '">' +
            '<span class="toc-num">' + String(c.i).padStart(2,'0') + '</span>' + esc(c.title) + '</a>';
  });
  nav.innerHTML = html;
  var filter = document.getElementById('toc-filter');
  if(filter){
    filter.addEventListener('input', function(){
      var q = filter.value.trim().toLowerCase();
      var items = nav.querySelectorAll('.toc-item');
      var heads = nav.querySelectorAll('.part');
      for(var j=0;j<items.length;j++){
        items[j].style.display = (!q || items[j].dataset.title.indexOf(q) >= 0 || String(items[j].textContent).indexOf(q) >= 0) ? '' : 'none';
      }
      for(var k=0;k<heads.length;k++){ heads[k].style.display = q ? 'none' : ''; }
    });
  }
  if(cur !== null){
    var act = nav.querySelector('.active');
    if(act && act.scrollIntoView) act.scrollIntoView({block:'center'});
  }
}

function bookInit(cur){
  buildToc(cur);
  var menu = document.getElementById('menu-btn');
  var sidebar = document.querySelector('.sidebar');
  var backdrop = document.getElementById('backdrop');
  if(menu){
    menu.addEventListener('click', function(){
      sidebar.classList.toggle('open');
      if(backdrop) backdrop.classList.toggle('show');
    });
  }
  if(backdrop){
    backdrop.addEventListener('click', function(){
      sidebar.classList.remove('open'); backdrop.classList.remove('show');
    });
  }
  if(cur !== null){
    var prev = document.getElementById('prev-link');
    var next = document.getElementById('next-link');
    if(cur > 0 && prev){ prev.href = CHAPTERS[cur-1].file; prev.textContent = '← ' + String(cur-1).padStart(2,'0') + ' ' + CHAPTERS[cur-1].title; }
    if(cur < CHAPTERS.length-1 && next){ next.href = CHAPTERS[cur+1].file; next.textContent = String(cur+1).padStart(2,'0') + ' ' + CHAPTERS[cur+1].title + ' →'; }
  }
}

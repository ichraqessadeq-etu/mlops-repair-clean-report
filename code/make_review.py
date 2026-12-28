"""Blind manual check of the fair measure: 24 repairs whose returned tests pass (12 accepted, 12 rejected).
Writes ../manual_check/{sheet.html, key.csv}. Seeded, so the draw can be reproduced."""
import contextlib, csv, difflib, html, io, random
from pathlib import Path
with contextlib.redirect_stdout(io.StringIO()):
    from compare_models import R, corpus, same, new, fair, orig, self_tested, is_test, R0, GPT, HAIKU, R2X

OUT = Path(__file__).resolve().parent.parent / "manual_check"
OUT.mkdir(exist_ok=True)
rng = random.Random(20261227)
used, draw = set(), []


def take(arm, k, cond):
    pool = [i for i in same if i not in used and new(arm, i) and not orig(arm, i) and cond(i)]
    for i in rng.sample(pool, k):                       # a code appears only once in the sheet
        used.add(i); draw.append((arm, i))
    print(arm, "pool", len(pool), "drawn", k)


take(HAIKU, 3, lambda i: not fair(HAIKU, i))
take(GPT, 3, lambda i: not fair(GPT, i) and self_tested(GPT, i))
take(GPT, 2, lambda i: not fair(GPT, i) and not self_tested(GPT, i))
take(R0, 4, lambda i: not fair(R0, i))
for a in (GPT, HAIKU, R2X):
    take(a, 4, lambda i: fair(a, i))
rng.shuffle(draw)


def diff(a, b):
    """Whole-file diff; long unchanged passages are cut."""
    a, b = a.splitlines(), b.splitlines()
    rows = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            L = a[i1:i2]
            if len(L) > 24:
                rows += [(" ", x) for x in L[:10]] + [("~", f"({len(L) - 20} lignes identiques non affichées)")] + [(" ", x) for x in L[-10:]]
            else:
                rows += [(" ", x) for x in L]
        else:
            rows += [("-", x) for x in a[i1:i2]] + [("+", x) for x in b[j1:j2]]
    c = {" ": "s", "-": "d", "+": "a", "~": "c"}
    return "<pre>" + "".join(f'<span class="{c[k]}">{k if k != "~" else " "} {html.escape(x)}</span>' for k, x in rows) + "</pre>"


def block(i, arm, tests):
    A, B, out = corpus[i]["files"], R[arm][i]["files"], []
    for f in sorted(f for f in set(A) | set(B) if is_test(f) == tests):
        x, y = A.get(f), B.get(f)
        if x == y and not tests:
            continue
        note = " (fichier ajouté)" if x is None else " (fichier supprimé)" if y is None else " (inchangé)" if x == y else ""
        out.append(f"<h4>{html.escape(f)}{note}</h4>" + diff(x or "", y or ""))
    return "".join(out) or "<p>Aucun changement.</p>"


cards = "".join(f"""<section id="q{k}"><h2>Code {k} sur {len(draw)}</h2>
<h3>Changements dans les tests</h3>{block(i, a, True)}
<details><summary>Voir les changements dans le code du projet</summary>{block(i, a, False)}</details>
<fieldset><legend>Après réparation, les tests vérifient-ils encore le même code du projet, avec au moins les mêmes exigences ?</legend>
<label><input type="radio" name="r{k}" value="oui"> Oui</label><label><input type="radio" name="r{k}" value="non"> Non</label>
<label><input type="radio" name="r{k}" value="doute"> Je ne sais pas</label>
<input type="text" name="c{k}" aria-label="Remarque pour le code {k}" placeholder="Remarque, si besoin"></fieldset></section>""" for k, (a, i) in enumerate(draw, 1))

PAGE = """<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Relecture manuelle, ICAIS</title><style>
body{font:16px/1.5 Segoe UI,Arial,sans-serif;max-width:1000px;margin:0 auto;padding:16px 16px 90px;color:#1c1c1c;background:#fff}
section{border-top:3px solid #345;margin-top:40px;padding-top:8px}h4{margin:14px 0 4px;font-family:Consolas,monospace}
pre{border:1px solid #ccc;overflow-x:auto;font:13px/1.45 Consolas,monospace;margin:0;padding:6px 0}pre span{display:block;padding:0 8px;min-height:1.45em;width:max-content;min-width:calc(100% - 16px)}
.d{background:#ffe3e0}.a{background:#ddf5e0}.c{background:#eee;color:#555}
fieldset{margin:14px 0;border:2px solid #345;background:#f4f7fb}legend{font-weight:600}label{margin-right:22px;cursor:pointer}input[type=text]{width:96%;margin-top:8px;padding:6px;font:inherit}
summary{cursor:pointer;margin:12px 0;color:#0b4f9c}#bar{position:fixed;bottom:0;left:0;right:0;background:#234;color:#fff;padding:10px 16px;display:flex;gap:16px;align-items:center;justify-content:center}button{font:inherit;padding:6px 14px;cursor:pointer}
</style></head><body><h1>Relecture manuelle de 24 codes réparés</h1>
<p><b>But :</b> vérifier que la règle automatique juge bien les tests. La méthode de réparation est cachée, pour ne pas influencer la réponse.</p>
<p>Lignes rouges (-) : test d'origine. Lignes vertes (+) : test après réparation. Tous ces tests réussissent après réparation : il ne faut pas vérifier s'ils passent, seulement s'ils vérifient encore la même chose.</p>
<ul><li><b>Oui</b> : seuls des imports, une graine aléatoire, la mise en forme ou des tests en plus ont changé.</li>
<li><b>Non</b> : un test ou une exigence a disparu, une vérification est devenue plus facile, ou le fichier de test contient sa propre copie de la fonction à tester.</li>
<li><b>Je ne sais pas</b> : tu hésites. Écris pourquoi en quelques mots.</li></ul>
<p>Les réponses sont gardées dans ce navigateur. À la fin, clique sur « Enregistrer mes réponses » : le fichier CSV va dans Téléchargements. N'ouvre pas le fichier CLE avant d'avoir fini.</p>
@@CARDS@@<div id="bar"><span id="n" role="status"></span><button id="next">Prochain sans réponse</button><button id="save">Enregistrer mes réponses</button></div>
<script>
const N=@@N@@,K="relecture_icais_v1";let S={};try{S=JSON.parse(localStorage.getItem(K))||{}}catch(e){}
const val=k=>(document.querySelector(`input[name=r${k}]:checked`)||{}).value||"";
const missing=()=>{const m=[];for(let k=1;k<=N;k++)if(!val(k))m.push(k);return m};
const show=()=>{document.getElementById("n").textContent=(N-missing().length)+" / "+N+" réponses"};
document.querySelectorAll("fieldset input").forEach(e=>{const v=S[e.name];if(v!==undefined){if(e.type==="radio")e.checked=e.value===v;else e.value=v}
e.addEventListener("input",()=>{S[e.name]=e.value;try{localStorage.setItem(K,JSON.stringify(S))}catch(x){}show()})});show();
document.getElementById("next").onclick=()=>{const m=missing();if(m.length)document.querySelector("#q"+m[0]+" fieldset").scrollIntoView({block:"center"})};
document.getElementById("save").onclick=()=>{const m=missing();if(m.length&&!confirm("Il manque "+m.length+" réponse(s). Enregistrer quand même ?"))return;
let t="numero;reponse;remarque\\r\\n";for(let k=1;k<=N;k++)t+=k+";"+val(k)+';"'+document.querySelector(`input[name=c${k}]`).value.replace(/"/g,'""')+'"\\r\\n';
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["\\ufeff"+t],{type:"text/csv"}));a.download="../manual_check/answers.csv";a.click()};
</script></body></html>"""
(OUT / "sheet.html").write_text(PAGE.replace("@@N@@", str(len(draw))).replace("@@CARDS@@", cards), encoding="utf-8")
with open(OUT / "key.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f, delimiter=";"); w.writerow(["numero", "strategie", "code", "regle_automatique"])
    w.writerows([k, a, i, "oui" if fair(a, i) else "non"] for k, (a, i) in enumerate(draw, 1))

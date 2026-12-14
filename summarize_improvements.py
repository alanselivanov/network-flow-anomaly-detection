"""Build the Russian handover from measured, arithmetically checked artifacts."""
import csv
import json
import math
from pathlib import Path

import numpy as np

from pilot_isolation_forest import ROOT, read_json
from verify_experiment import fingerprint
from run_experiment import write_json


FOLDER=ROOT/"improvements"


def percent(x): return f"{100*x:.3f}%"
def interval(x): return f"{x['delta_pp']:+.3f} [{x['ci95_pp'][0]:+.3f}; {x['ci95_pp'][1]:+.3f}]"


def main():
    final=[]; attack_rows=[]; all_versions=[]
    for dataset,old_directory in (("2018_corrected","results"),("2017_corrected","results_2017")):
        old=read_json(ROOT/"experiment"/old_directory/"summary.json")
        refined=read_json(FOLDER/dataset/"summary.json")
        for name,result in refined["models"].items():
            records=[read_json(FOLDER/dataset/f"{name}_test_{seed}.json") for seed in (42,43,44,45,46)]
            for method in ("global","context"):
                for key,value in result["means"][method].items():
                    assert math.isclose(value,float(np.mean([r[method][key] for r in records])),rel_tol=1e-12,abs_tol=1e-12)
            all_versions.append({"dataset":dataset,"model":name,"stage":"common11","variant":result["selection"]["chosen"],"means":result["means"],"tests":result["tests"]})
            if dataset=="2018_corrected" and name=="isolation_forest":
                chosen=read_json(FOLDER/"isolation_refinement_2018_corrected/summary.json")
                variant=chosen["selection"]["chosen"]
                records=[read_json(FOLDER/"isolation_refinement_2018_corrected"/f"test_{seed}.json") for seed in (42,43,44,45,46)]
                result={"means":chosen["means"],"tests":chosen["tests"]}
                dimension=3
            else:
                variant=refined["models"][name]["selection"]["chosen"]; dimension=11
            for r in records:
                for method in ("global","context"):
                    confusion=r[method]["confusion"]
                    assert sum(confusion.values())==500000
                    assert math.isclose(r[method]["fpr"],confusion["fp"]/(confusion["fp"]+confusion["tn"]),rel_tol=1e-12)
                    assert math.isclose(r[method]["recall"],confusion["tp"]/(confusion["tp"]+confusion["fn"]),rel_tol=1e-12)
            for method in ("global","context"):
                for key,value in result["means"][method].items():
                    assert math.isclose(value,float(np.mean([r[method][key] for r in records])),rel_tol=1e-12,abs_tol=1e-12)
            row={"dataset":dataset,"model":name,"variant":variant,"input_features":dimension,"baseline_global":old["models"][name]["means"]["global"],**result}
            final.append(row)
            for label,entry in records[0]["global"]["by_attack_type"].items():
                attack_rows.append({"dataset":dataset,"model":name,"label":label,"rows":entry["rows"],"global_recall":float(np.mean([r["global"]["by_attack_type"][label]["recall"] for r in records])),"context_recall":float(np.mean([r["context"]["by_attack_type"][label]["recall"] for r in records]))})
    write_json(FOLDER/"final_comparison.json",{"status":"Exploratory refinements; earlier test material reused","final_models":final,"common_feature_models":all_versions})
    with (FOLDER/"attack_type_metrics.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(attack_rows[0])); writer.writeheader(); writer.writerows(attack_rows)
    flat=[]
    for row in final:
        flat.append({"dataset":row["dataset"],"model":row["model"],"variant":row["variant"],"input_features":row["input_features"],
                     **{f"{method}_{key}":value for method in ("global","context") for key,value in row["means"][method].items()},
                     "hypothesis_supported_conditionally":row["tests"]["hypothesis_supported"]})
    with (FOLDER/"final_comparison.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    lines=["# Улучшение моделей и результат проверки\n",
        "Обнаружение атак заметно улучшено на тех же подготовленных данных. Общая гипотеза ИПМ — польза контекстных порогов для обеих моделей на основном и дополнительном наборах — по-прежнему не подтверждена целиком. На CICIDS2017 обе улучшенные модели проходят заданный статистический критерий в этом исследовательском прогоне; на основном CSE-CIC-IDS2018 — нет.\n",
        "Первая статья по ИПМ является обзором. Полная английская рукопись сохранена отдельно в `../article/Behavioral_IoCs_Systematic_Review_EN.docx`. Новые собственные результаты не выданы в ней за опубликованные результаты других авторов.\n",
        "## Что изменилось\n",
        "1. Ранее рассчитанные признаки истории теперь включены во вход моделей: число предшествующих завершённых потоков от источника, число уникальных IP назначения и число уникальных портов назначения за 60 секунд. Окно привязано к оценке окончания потока; текущий поток и потоки с тем же либо более поздним окончанием исключены. История сбрасывается между файлами дней. Это модель анализа после завершения потока, не готовая система онлайн-обнаружения до окончания соединения.\n",
        "2. В первом улучшении сравнивались 8 логарифмированных потоковых признаков и те же 8 плюс 3 признака истории. IF: 300 деревьев, max_samples=1024, seed 42–46. AE: d→24→12→4→12→24→d, log1p и StandardScaler, максимум 200 эпох, остановка после 15 эпох без улучшения, выбор лучшего состояния по временной нормальной holdout-части train. Масштабирование училось на обучении.\n",
        "3. Вариант выбирался по среднему Recall на отдельном dev, при равенстве — по Average Precision. На обоих наборах выиграл вариант с историей. Все кандидаты и их метрики dev сохранены. Порог по-прежнему определяется по 50 000 нормальных calibration-записей, без использования атак calibration.\n",
        "4. На CSE-CIC-IDS2018 IF с 11 признаками всё ещё имел Recall 6,468%. Дополнительно сравнил на dev три признака истории и историю плюс три показателя размера потока с ранее выбранными 11 признаками. Победила история без дополнительных признаков: Recall dev 99,996%, затем Recall test 92,303%. Вариант с шестью признаками имел Recall dev 0%; у 11 признаков он также был 0% при принятом пороге. Это показывает влияние представления на этот прогон, а не доказывает универсальную бесполезность остальных признаков.\n",
        "5. Пересчитаны Precision, Recall, F1, FPR, ROC-AUC, Average Precision, трапецеидальный PR-AUC, Accuracy, матрицы ошибок и результаты по типам атак. По пять seed, 500 000 test-записей на датасет. Исходные экспериментальные файлы не заменены.\n",
        "6. Для улучшенных моделей пересчитаны объяснения на общей фиксированной подвыборке 50 000 test-записей. Остатки AE и DIFFI IF вычисляются по фактическим входам каждой модели. Добавлены контролируемые изменения частоты и разнообразия, сохранены проверки объёма и динамики пакетов.\n",
        "## Измеренные изменения глобального варианта\n",
        "Все значения — средние пяти обучений. Старый вариант использовал 8 потоковых признаков. Новый IF2018 использует 3 признака истории, остальные итоговые модели — 11. Поэтому это улучшение полного конвейера, а не сравнение только архитектур при одинаковых входах. Общее сравнение с 11 признаками сохранено в `2018_corrected` и `2017_corrected`.\n",
        "| Набор | Модель | Recall раньше → сейчас | FPR раньше → сейчас | Precision сейчас | F1 сейчас |\n|---|---|---:|---:|---:|---:|"]
    for r in final:
        b,g=r["baseline_global"],r["means"]["global"]
        lines.append(f"| {r['dataset']} | {r['model']} | {percent(b['recall'])} → {percent(g['recall'])} | {percent(b['fpr'])} → {percent(g['fpr'])} | {percent(g['precision'])} | {g['f1']:.4f} |")
    lines.extend(["\nРост Recall сопровождается ростом FPR относительно старого глобального варианта. Целевой 1% относится к эмпирическому бюджету calibration, а фактический test FPR достигает примерно 1,2–1,8%. Нельзя утверждать, что все показатели улучшились.\n",
        "## Контекстный порог против глобального\n",
        "Разницы — контекстный минус глобальный, в процентных пунктах. В квадратных скобках — 95% парный bootstrap-интервал по 30-минутным блокам внутри тестовых дней, 2 000 повторов. В каждом повторе усредняются пять фиксированных seed. Интервал не охватывает независимую вариативность обучения и будущих сетей.\n",
        "Критерий: верхняя граница ΔFPR меньше нуля и нижняя граница ΔRecall не ниже −2 п. п.\n",
        "| Набор | Модель | ΔFPR и 95% CI, п. п. | ΔRecall и 95% CI, п. п. | Критерий выполнен |\n|---|---|---:|---:|---|"])
    for r in final:
        t=r["tests"]
        lines.append(f"| {r['dataset']} | {r['model']} | {interval(t['fpr'])} | {interval(t['recall'])} | {'Да, условно в этом прогоне' if t['hypothesis_supported'] else 'Нет'} |")
    lines.extend(["\nУ AE2018 средний проигрыш Recall меньше 2 п. п., но нижняя граница интервала около −5,41 п. п. Поэтому объявлять доказанное сохранение Recall нельзя. IF2018 с историей теряет в среднем около 2,92 п. п. при контекстном пороге, и FPR растёт. Контекстная схема требует дальнейшего исследования, а не переименования неудачи в успех.\n",
        "## Какие атаки и поведения остаются проблемой\n",
        "Подробности по всем представленным типам есть в `attack_type_metrics.csv`. На CSE-CIC-IDS2018 большая часть атак теста — DDoS-HOIC, поэтому высокий общий Recall ещё не означает одинаковое качество для Botnet и редких Web Attacks. Типы с несколькими записями нельзя оценивать надёжно; SQL и Dropbox не представлены в используемой 500-тысячной выборке.\n",
        "| Набор | Модель | Тип | Число записей | Recall global | Recall context |\n|---|---|---|---:|---:|---:|"])
    for row in attack_rows:
        if row["dataset"]=="2018_corrected" and row["label"] in ("DDoS-HOIC","Botnet Ares","Infiltration - NMAP Portscan"):
            lines.append(f"| {row['dataset']} | {row['model']} | {row['label']} | {row['rows']} | {percent(row['global_recall'])} | {percent(row['context_recall'])} |")
    lines.extend(["\nIF2018 с тремя признаками истории не видит изменение объёма или динамики отдельного потока при неизменной истории. В контролируемых векторах не было новых алертов на эти изменения. Это существенное ограничение выбранного представления: высокая полнота на массовых атаках не делает его универсальным детектором.\n",
        "## Объяснения\n",
        "Для каждого seed в каждой модели проверяется один и тот же 50-тысячный cohort. Описания используют три положительных вклада и нормальный диапазон p05–p95 соответствующего контекста. Допускается `unassigned`. Проверки категорий и устойчивости не доказывают реальную компрометацию или причинность.\n",
        "| Набор | Модель | Jaccard алертов | Совпадение основной категории на общих алертах | Jaccard топ-признаков |\n|---|---|---:|---:|---:|"])
    for dataset in ("2018_corrected","2017_corrected"):
        explanations=read_json(FOLDER/f"explanations_{dataset}/summary.json")
        for model,result in explanations["models"].items():
            s=result["stability"]
            lines.append(f"| {dataset} | {model} | {s['alert_jaccard']:.4f} | {s['same_category']:.4f} | {s['top_feature_jaccard']:.4f} |")
    lines.extend(["\nУ IF2018 всего три входа и top-k=3, поэтому Jaccard топ-признаков, равный 1, сам по себе почти ничего не доказывает. Высокая согласованность категорий также не заменяет проверку специалистом. Словарь совместимости с типами атак уточнён: для DDoS допускается интенсивность соединений. Его показатели нельзя напрямую сравнивать со старой долей совпадения, где были другие категории и история не была входом модели.\n",
        "На каждый сценарий приходится 128 исходных нормальных векторов × 5 seed = 640 проверок. Это изменения признаков, а не новые сетевые трассы. У AE2018 изменение объёма вызывает много алертов, но ожидаемая категория объёма присваивается лишь в 71 из 640 проверок; изменение динамики пакетов даёт всего 20 алертов и 6 совпадений категории. Следовательно, слабые стороны интерпретации и чувствительности остаются. Частота и разнообразие проходят заметно лучше. Все индивидуальные случаи сохранены в `explanations_*/controls.csv`, доказательства для seed 42 — в `evidence_seed42.jsonl`.\n",
        "## Почему это ещё не независимое подтверждение\n",
        "Исходный test уже просматривался при прошлом аудите, и улучшения исследуют причины увиденных ошибок. Внутри новых сравнений выбор кандидата выполнялся на dev, однако весь процесс остаётся exploratory. Это честное улучшение на известном материале. Для подтверждающей второй статьи нужен новый ранее неиспользованный период/сценарий или независимый внешний набор и заранее зафиксированная процедура.\n",
        "Calibration использовалась для расчёта порогов кандидатов при их сравнении на dev, поэтому косвенно участвовала в выборе варианта. Это не полностью нетронутая после выбора модели калибровочная выборка. Для строгого подтверждения нужны заранее замороженный выбор и новая независимая calibration. Метки атак calibration в подбор не попадали.\n",
        "История рассчитывается из всех наблюдаемых потоков, без использования их меток. Нормальная метка обучаемой строки не гарантирует, что её предшествующее окно не содержит атакующих потоков. Это естественно для наблюдаемого трафика, но загрязнение нормального поведенческого профиля стоит проверить отдельно. Замеры вычислительных затрат здесь не являются полноценным тестом онлайн-пропускной способности; особенно не измерялась задержка экспорта потоков.\n",
        "## Что проверено\n",
        "Совпадение ключей train/calibration/test с прежним экспериментом; отсутствие атак в используемых train и calibration; бюджеты калибровки; конечность оценок; арифметика матриц ошибок и средних. Сохранённые checkpoint seed 42 повторно оценены для обеих семей на обоих наборах и для дополнительного IF2018. Все численные метрики этого replay совпали в допуске 1e-12. Это replay сохранённых моделей, не повторное обучение всех новых моделей с нуля.\n",
        "История независимо пересчитана через self-join, а не оконную функцию подготовки, для 16 выбранных записей из четырёх файлов обоих наборов. Проверены источники с большой историей. Эти точечные проверки подтверждают реализацию в проверенных местах и не являются новой полной разметкой 65 миллионов потоков. Протокол — `verification.json`, контрольные суммы итогового комплекта — `artifact_manifest.json`.\n",
        "## Как самому повторить\n",
        "Подготовленные Parquet уже находятся в `../data/prepared`. Инструкции скачивания и обработки исходных ZIP — в корневом `../README.md`. Для обычного Python 3.12 из папки NIRM:\n",
        "```powershell\npy -3.12 -m venv .venv\n.\\.venv\\Scripts\\python.exe -m pip install -r pilot/requirements.txt\n.\\.venv\\Scripts\\python.exe improve_models.py --dataset 2018_corrected --output data/work/new-training/2018_corrected\n.\\.venv\\Scripts\\python.exe improve_models.py --dataset 2017_corrected --output data/work/new-training/2017_corrected\n.\\.venv\\Scripts\\python.exe refine_isolation_forest.py --base-folder data/work/new-training/2018_corrected --output data/work/new-training/isolation_refinement_2018_corrected\n```\n",
        "Используй новую пустую папку для полного обучения. Если checkpoint и JSON уже существуют, `improve_models.py` возобновляет работу с ними; это не новый fit. Сохраняются все 20 кандидатов на датасет, выбранные варианты и тестовые отчёты. В дополнительной абляции обучаются ещё 10 IF-кандидатов для 2018 года. На другой машине время и небольшие численные погрешности могут отличаться. Зафиксированные версии и исходный Python 3.12.14 записаны в проверках.\n",
        "Повторная проверка текущего сохранённого комплекта и пересборка отчёта:\n",
        "```powershell\n.\\.venv\\Scripts\\python.exe verify_improvements.py\n.\\.venv\\Scripts\\python.exe explain_improvements.py\n.\\.venv\\Scripts\\python.exe summarize_improvements.py\n```\n",
        "Эти три команды работают с текущими папками `improvements`, проверяют checkpoint и пересчитывают объяснения. Результаты свежего обучения из `data/work/new-training` лежат отдельно для сравнения, исходные артефакты не нужно удалять.\n",
        "## Что улучшать дальше\n",
        "Приоритеты: новый независимый confirmatory test; более надёжная работа с редкими типами атак; согласованная по моделям абляция истории и потоковых признаков; более устойчивые объяснения объёма и динамики; исследование порогов с частичным объединением редких контекстов и учётом сдвига распределения. Проверять эти варианты нужно с фиксацией бюджета и допустимого проигрыша Recall, сохраняя также отрицательные результаты. Новый успешный основной эксперимент нельзя обещать заранее.\n"])
    (FOLDER/"README.md").write_text("\n".join(lines),"utf-8")
    paths=[ROOT/name for name in ("improve_models.py","refine_isolation_forest.py","verify_improvements.py","explain_improvements.py","summarize_improvements.py")]
    paths+=sorted(path for path in FOLDER.rglob("*") if path.is_file() and path.name!="artifact_manifest.json")
    write_json(FOLDER/"artifact_manifest.json",{"files":[fingerprint(path) for path in paths]})
    print("Final model configurations:",len(final),"attack-type records:",len(attack_rows),"manifest files:",len(paths))
    print("\n".join(f"{r['dataset']} {r['model']} recall {r['means']['global']['recall']:.6f} fpr {r['means']['global']['fpr']:.6f}" for r in final))


if __name__=="__main__": main()

import pickle

from flask import Flask, request, render_template

app = Flask(__name__)

with open(f"Model/model_iris_knn.pkl", "rb") as model_file:
    model_iris_knn = pickle.load(model_file)

with open(f"Model/model_balance_knn.pkl", "rb") as model_file:
    model_balance_knn = pickle.load(model_file)

with open(f"Model/model_iris_nb.pkl", "rb") as model_file:
    model_iris_nb = pickle.load(model_file)

with open(f"Model/model_balance_nb.pkl", "rb") as model_file:
    model_balance_nb = pickle.load(model_file)

with open(f"Model/model_rumah_regresi.pkl", "rb") as model_file:
    model_rumah_regresi = pickle.load(model_file)

with open(f"Model/model_concrete_regresi.pkl", "rb") as model_file:
    model_concrete_regresi = pickle.load(model_file)

label_balance = {
    "L": "Left",
    "B": "Balance",
    "R": "Right",
}

@app.route("/")
@app.route("/regresi", methods=['GET'])
def page_regresi():
    active_form = request.args.get("form",  "form_a")
    if active_form not in ("form_a", "form_b"):
        active_form = "form_a"
    return render_template("page_regresi.html", active_form = active_form, prediction_a=None, prediction_b=None, inputs_a=None, inputs_b=None,)

@app.route("/predict/regresi/hargarumah", methods=["POST"])
def predict_regresi_hargaRumah():
    luasM2 = float(request.form['luasM2'])
    kamar = float(request.form['kamar'])
    kamarMandi = float(request.form['kamarMandi'])
    usiaRumah = float(request.form['usiaRumah'])
    jarakKota = float(request.form['jarakKota'])

    inputs = {"luasM2": luasM2, "kamar": kamar, "kamarMandi": kamarMandi, "usiaRumah": usiaRumah, "jarakKota": jarakKota}
    new_data = [[luasM2, kamar, kamarMandi, usiaRumah, jarakKota]]
    predict = model_rumah_regresi.predict(new_data)[0]
    predict = f"{predict:.3f}"


    return render_template("page_regresi.html", prediction_a = predict, inputs_a = inputs, active_form = "form_a",)

@app.route("/predict/regresi/concrete", methods=["POST"])
def predict_regresi_concreteStr():
    cement = float(request.form['cement'])
    blast = float(request.form['blast'])
    flyAsh = float(request.form['flyAsh'])
    water = float(request.form['water'])
    sprPlas = float(request.form['sprPlas'])
    coarseAgg = float(request.form['coarseAgg'])
    fineAgg = float(request.form['fineAgg'])
    age = float(request.form['age'])

    inputs = {"cement": cement, "blast": blast, "flyAsh": flyAsh, "water": water, "sprPlas": sprPlas, "coarseAgg": coarseAgg, "fineAgg": fineAgg, "age": age}
    new_data = [[cement, blast, flyAsh, water, sprPlas, coarseAgg, fineAgg, age]]
    predict = model_concrete_regresi.predict(new_data)[0]
    predict = f"{predict:.3f}"

    return render_template("page_regresi.html", prediction_b = predict, inputs_b = inputs, active_form = "form_b",)



@app.route("/knn", methods=['GET'])
def page_knn():
    active_form = request.args.get("form",  "form_a")
    if active_form not in ("form_a", "form_b"):
        active_form = "form_a"
    return render_template("page_knn.html", active_form = active_form, prediction_a=None, prediction_b=None, inputs_a=None, inputs_b=None,)

@app.route("/predict/knn/iris", methods=["POST"])
def predict_knn_iris():
    sl = float(request.form['sepalL'])
    sw = float(request.form['sepalW'])
    pl = float(request.form['petalL'])
    pw = float(request.form['petalW'])

    inputs = {"sl": sl, "sw": sw, "pl": pl, "pw": pw}
    new_data = [[sl, sw, pl, pw]]
    predict = str(model_iris_knn.predict(new_data)[0])

    return render_template("page_knn.html", prediction_a = predict, inputs_a = inputs, active_form = "form_a",)

@app.route("/predict/knn/balance", methods=["POST"])
def predict_knn_balance():
    lw = float(request.form['lWeight'])
    ld = float(request.form['lDis'])
    rw = float(request.form['rWeight'])
    rd = float(request.form['rDis'])

    inputs = {"lw": lw, "ld": ld, "rw": rw, "rd": rd}
    new_data = [[lw, ld, rw, rd]]
    predict = str(model_balance_knn.predict(new_data)[0])
    predict_label = label_balance.get(predict, predict)

    return render_template("page_knn.html", prediction_b = predict_label, inputs_b = inputs, active_form = "form_b",)



@app.route("/nb", methods=['GET'])
def page_nb():
    active_form = request.args.get("form",  "form_a")
    if active_form not in ("form_a", "form_b"):
        active_form = "form_a"
    return render_template("page_nb.html", active_form = active_form, prediction_a=None, prediction_b=None, inputs_a=None, inputs_b=None,)

@app.route("/predict/nb/iris", methods=["POST"])
def predict_nb_iris():
    sl = float(request.form['sepalL'])
    sw = float(request.form['sepalW'])
    pl = float(request.form['petalL'])
    pw = float(request.form['petalW'])

    inputs = {"sl": sl, "sw": sw, "pl": pl, "pw": pw}
    new_data = [[sl, sw, pl, pw]]
    predict = str(model_iris_nb.predict(new_data)[0])

    return render_template("page_nb.html", prediction_a = predict, inputs_a = inputs, active_form = "form_a",)

@app.route("/predict/nb/balance", methods=["POST"])
def predict_nb_balance():
    lw = float(request.form['lWeight'])
    ld = float(request.form['lDis'])
    rw = float(request.form['rWeight'])
    rd = float(request.form['rDis'])

    inputs = {"lw": lw, "ld": ld, "rw": rw, "rd": rd}
    new_data = [[lw, ld, rw, rd]]
    predict = str(model_balance_nb.predict(new_data)[0])
    predict_label = label_balance.get(predict, predict)

    return render_template("page_nb.html", prediction_b = predict_label, inputs_b = inputs, active_form = "form_b",)






if __name__ == "__main__":
    app.run(debug=True)
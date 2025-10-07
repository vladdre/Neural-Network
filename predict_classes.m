% Sursa de inspiratie: Tema1 MN
%                      https://stackoverflow.com/questions/26205287/octave-position-of-maximum-value-in-column
function [classes] = predict_classes(X, weights, ...
  input_layer_size, hidden_layer_size, ...
  output_layer_size)

% Se salveaza dimensiunile straturilor in niste variabile pentru a fi randuri mai scurte
% de cod
inp = input_layer_size;
hid = hidden_layer_size;
out = output_layer_size;

% Se calculeaza numarul de elemente pentru Theta1
% pentru a putea imparti vectorul coloana params
numar_Theta1 = hid * (inp + 1);

% Se construiesc Theta1 si Theta2 cu elementele lor din params
Theta1 = reshape(weights(1:numar_Theta1, 1), hid, (inp + 1));
Theta2 = reshape(weights((numar_Theta1 + 1):end, 1), out, (hid + 1));

% Se extrag dimensiunile matricei de exemple pentru antrenament
[linii, coloane] = size(X);

% Pentru eficienta in loc sa luam cate o linie din X se transpune si se
% adauga la inecput o linie de 1, astfel obtinandu se coloanele a1 una langa alta
a1 = X';
a1 = [ones(1, linii); a1];

% Se calculeaza direct matricea rezultatelor intermediare z2 si
% matricea activarilor din stratul hidden a2 cu formulele
z2 = Theta1 * a1;
a2 = sigmoid(z2);

% Se adauga linia de 1 la inceput pentru a obtine coloanele a2 una langa alta
a2 = [ones(1, linii); a2];

% Se vor folosi formulele si pentru z3 si a3
z3 = Theta2 * a2;
a3 = sigmoid(z3);

% Se va face maximul de pe linii din transpusa lui a3
% deoarece am transpus initial matricea X
% si salvam indicele coloanei in vectorul linie classes
[valoare, classes] = max(a3', [], 2);

end
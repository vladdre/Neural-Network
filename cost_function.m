% Sursa de inspiratie: Tema1 MN
%                      https://octave.sourceforge.io/communications/function/reshape.html
%                      https://octave.sourceforge.io/octave/function/sum.html
%                      https://docs.octave.org/v4.4.0/Arithmetic-Ops.html
%                      https://docs.octave.org/v4.2.0/Index-Expressions.html
function [J, grad] = cost_function (params, X, y, lambda, ...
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
Theta1 = reshape(params(1:numar_Theta1, 1), hid, (inp + 1));
Theta2 = reshape(params((numar_Theta1 + 1):end, 1), out, (hid + 1));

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

% Valorile prezise h vor fi chiar matricea activarilor din stratul output a3
h = a3;

% Se va face o matrice patratica de out x out cu elementele lui y expandate la vectori din
% baza canonica
y_expandat = eye(out)(y, :)';

suma1 = 0;
suma2 = 0;

% Se va folosi formula pentru functia de cost din stratul output J
% unde suma1 este primul termen din formula
% si suma2 e al doilea
suma1 = sum(sum(-y_expandat .* log(h) - (1 - y_expandat) .* log(1 - h))) / linii;
suma2 = (sum(sum(Theta1(:, 2:end) .^ 2)) + sum(sum(Theta2(:, 2:end) .^ 2))) * (lambda / (2 * linii));
J = suma1 + suma2;

% Se initializeaza matricele cu gradientii ce fac trecerea din 2 straturi
DELTA1 = zeros(hid, (inp + 1));
DELTA2 = zeros(out, (hid + 1));

% Se calculeaza derivata lui sigmoid pentru valorile lui z2
derivata_sigmoid = sigmoid(z2) .* (1 - sigmoid(z2));

% Se calculeaza eroarea in stratul de output si se retin gradientii ce fac trecerea dintre stratul
% intermediar la cel de output
delta3 = a3 - y_expandat;
DELTA2 = DELTA2 + delta3 * a2';

% Se calculeaza eroarea in stratul de hidden si se retin gradientii ce fac trecerea dintre stratul
% de input la cel de hidden
delta2 = (Theta2(:, 2:end)' * delta3) .* derivata_sigmoid;
DELTA1 = DELTA1 + delta2 * a1';

% Se calculeaza matricea gradientilor pentru DELTA1 cu formula
gradient1 = DELTA1 ./ linii;
gradient1(:, 2:end) = gradient1(:, 2:end) + Theta1(:, 2:end) .* (lambda / linii);

% Se calculeaza matricea gradientilor pentru DELTA2 cu formula
gradient2 = DELTA2 ./ linii;
gradient2(:, 2:end) = gradient2(:, 2:end) + Theta2(:, 2:end) .* (lambda / linii);

% Se construieste vectorul coloana grad ca fiind insiruirea celor 2 matrici gradient1 si gradient2
grad = [gradient1(:); gradient2(:)];

end
% Sursa de inspiratie: https://octave.sourceforge.io/octave/function/randperm.html
%                      https://octave.sourceforge.io/octave/function/floor.html
function [X_train, y_train, X_test, y_test] = split_dataset (X, y, percent)

  % Se extrag dimensiunile lui X
  [linii, coloane] = size(X);

  % Se salveaza matricea X in matricea Matrice,
  % iar vectorul y in vectorul vector
  Matrice = X;
  vector = y;

  % Se realizeaza o permutare aleatoare a numerelor de la 1 la linii
  % si se salveaza vectorul de indecsi amestecati in vectorul permutare
  permutare = randperm(linii);

  % Se aplica aceeasi permutare lui Matrice si lui vector
  Matrice = Matrice(permutare, :);
  vector = vector(permutare, 1);

  % Se calculeaza numarul de linii ce trebuiesc puse in setul train
  % si indexul de la care se pleaca pentru setul test
  numar_train = floor(linii * percent);
  index_test = numar_train + 1;

  % Se pun liniile corespunzatoare in cele 2 seturi
  X_train = Matrice(1:numar_train, :);
  X_test = Matrice(index_test:linii, :);

  y_train = vector(1:numar_train, 1);
  y_test = vector(index_test:linii, 1);

end
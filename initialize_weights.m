% Sursa de inspiratie: Tema1 MN
%                      https://octave.sourceforge.io/octave/function/rand.html
function [matrix] = initialize_weights (L_prev, L_next)

  % Se calculeaza epsilon dupa formula
  epsilon = sqrt(6) / sqrt(L_prev + L_next);

  % Se construieste matrix cu valori aleatore
  % din intervalul deschis -epsilon si epsilon
  matrix = rand(L_next, (L_prev + 1)) * (epsilon + epsilon) - epsilon;

end
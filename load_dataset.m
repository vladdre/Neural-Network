% Sursa de inspiratie: https://octave.sourceforge.io/octave/function/load.html
function [X, y] = load_dataset (path)

  % Load va prelua datele din path,
  % deoarece path e fisierul de intrare .mat in care e un anume
  % format ce poate fi citit cu load, specificandu se X, tipul lui, dimensiunile si
  % elementele lui si pentru y la fel
  load(path);

end
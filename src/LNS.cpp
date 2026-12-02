#include "LNS.h"
#include "ECBS.h"
#include "PBS.h"
#include <queue>
#include <algorithm>

namespace
{
int sampleNeighborSizeExp()
{
    static const int values[5] = {2, 4, 8, 16, 32};
    return values[rand() % 5];
}

int sampleNeighborSizeRange()
{
    return 5 + rand() % 12; // [5,16]
}
}

LNS::LNS(const Instance& instance, double time_limit, const string & init_algo_name, const string & replan_algo_name,
         const string & destory_name, int neighbor_size, int num_of_iterations, bool use_init_lns,
         const string & init_destory_name, bool use_sipp, int screen, PIBTPPS_option pipp_option) :
         BasicLNS(instance, time_limit, neighbor_size, screen),
         init_algo_name(init_algo_name),  replan_algo_name(replan_algo_name), initial_iteration_label(init_algo_name),
         num_of_iterations(num_of_iterations),
         use_init_lns(use_init_lns),init_destory_name(init_destory_name),
         path_table(instance.map_size), pipp_option(pipp_option), base_neighbor_size(neighbor_size)
{
    start_time = Time::now();
    replan_time_limit = time_limit;
    if (destory_name == "Adaptive")
    {
        ALNS = true;
        destroy_weights.assign(DESTORY_COUNT, 1);
        decay_factor = 0.01;
        reaction_factor = 0.01;
    }
    else if (destory_name == "RandomWalk")
        destroy_strategy = RANDOMWALK;
    else if (destory_name == "Intersection")
        destroy_strategy = INTERSECTION;
    else if (destory_name == "Random")
        destroy_strategy = RANDOMAGENTS;
    else if (destory_name == "RandomWalkProb")
        destroy_strategy = RANDOMWALKPROB;
    else
    {
        cerr << "Destroy heuristic " << destory_name << " does not exists. " << endl;
        exit(-1);
    }

    int N = instance.getDefaultNumberOfAgents();
    agents.reserve(N);
    for (int i = 0; i < N; i++)
        agents.emplace_back(instance, i, use_sipp);
    preprocessing_time = ((fsec)(Time::now() - start_time)).count();
    if (screen >= 2)
        cout << "Pre-processing time = " << preprocessing_time << " seconds." << endl;
}

void LNS::setReplanTimeLimit(double limit)
{
    if (limit > 0)
        replan_time_limit = min(limit, time_limit);
}

void LNS::setUniformNeighborMode(int mode)
{
    if (mode < 0)
        mode = 0;
    uniform_neighbor = mode;
    if (uniform_neighbor == 0)
        neighbor_size = base_neighbor_size;
}

void LNS::setTabuDiscount(double discount)
{
    if (discount <= 0)
        tabu_discount = 0;
    else
        tabu_discount = discount;
}

bool LNS::loadExternalSolution(const vector<Path>& initial_paths, const string& label,
                               bool skip_initial_phase, bool allow_conflicts)
{
    if ((int)initial_paths.size() != (int)agents.size())
        return false;

    path_table.reset();
    sum_of_costs = 0;
    for (size_t i = 0; i < agents.size(); ++i)
    {
        const auto& path = initial_paths[i];
        if (path.empty())
            return false;
        if (path.front().location != agents[i].path_planner->start_location ||
            path.back().location != agents[i].path_planner->goal_location)
            return false;
        agents[i].path = path;
        path_table.insertPath(agents[i].id, agents[i].path);
        sum_of_costs += (int)path.size() - 1;
    }
    initial_sum_of_costs = sum_of_costs;
    imported_initial_solution = skip_initial_phase;
    initial_iteration_label = label;
    neighbor.agents.resize(agents.size());
    for (int i = 0; i < (int)agents.size(); i++)
        neighbor.agents[i] = i;
    sum_of_costs_lowerbound = -1;
    allow_conflict_seed = allow_conflicts;
    return true;
}

void LNS::setFrozenAgents(const std::vector<char>& frozen, bool initial_only)
{
    frozen_agents = frozen;
    if ((int)frozen_agents.size() < (int)agents.size())
        frozen_agents.resize(agents.size(), false);
    frozen_initial_only = initial_only;
}

bool LNS::run()
{
    return runInternal(false);
}

bool LNS::runReplanOnly()
{
    if (!imported_initial_solution)
    {
        cerr << "[LNS] Replan-only mode requires an imported solution." << endl;
        return false;
    }
    return runInternal(true);
}

bool LNS::runInternal(bool skip_initialization)
{
    // only for statistic analysis, and thus is not included in runtime
    sum_of_distances = 0;
    for (const auto & agent : agents)
    {
        sum_of_distances += agent.path_planner->my_heuristic[agent.path_planner->start_location];
    }

    iteration_stats.clear();
    initial_solution_runtime = 0;
    start_time = Time::now();
    bool succ = true;
    bool skip_initial_phase = skip_initialization || imported_initial_solution;

    if (!skip_initial_phase)
    {
        if (screen > 1)
            cout << "[LNS] Generating initial solution..." << endl;
        succ = getInitialSolution();
        initial_solution_runtime = ((fsec)(Time::now() - start_time)).count();
        if (!succ && initial_solution_runtime < time_limit)
        {
            if (use_init_lns)
            {
                if (screen > 1)
                    cout << "[LNS] Generating initial solution using InitLNS..." << endl;
                for (int id : neighbor.agents)
                {
                    if ((int)frozen_agents.size() > id && frozen_agents[id])
                        continue;
                    if (!agents[id].path.empty())
                    {
                        path_table.deletePath(agents[id].id, agents[id].path);
                        agents[id].path.clear();
                    }
                }
                init_lns = new InitLNS(instance, agents, time_limit - initial_solution_runtime,
                        replan_algo_name,init_destory_name, neighbor_size, screen);
                succ = init_lns->run();
                if (succ) // accept new paths
                {
                    path_table.reset();
                    for (const auto & agent : agents)
                    {
                        path_table.insertPath(agent.id, agent.path);
                    }
                    init_lns->clear();
                    initial_sum_of_costs = init_lns->sum_of_costs;
                    sum_of_costs = initial_sum_of_costs;
                }
                else
                {
                    size_t idx = 0;
                    for (int id : neighbor.agents)
                    {
                        if ((int)frozen_agents.size() > id && frozen_agents[id])
                            continue;
                        agents[id].path = neighbor.old_paths[idx++];
                        if (!agents[id].path.empty())
                            path_table.insertPath(agents[id].id, agents[id].path);
                    }
                }
                initial_solution_runtime = ((fsec)(Time::now() - start_time)).count();
            }
            else // use random restart
            {
                while (!succ && initial_solution_runtime < time_limit)
                {
                    succ = getInitialSolution();
                    initial_solution_runtime = ((fsec)(Time::now() - start_time)).count();
                    restart_times++;
                }
            }
        }
    }

    runtime = ((fsec)(Time::now() - start_time)).count();
    if (!skip_initial_phase)
    {
        iteration_stats.emplace_back(neighbor.agents.size(),
                                     initial_sum_of_costs, initial_solution_runtime, init_algo_name);
        runtime = initial_solution_runtime;
        if (succ)
        {
            if (screen > 1)
            {
                vector<Path*> paths(agents.size());
                for (size_t i = 0; i < agents.size(); i++)
                    paths[i] = &agents[i].path;
                bool valid = instance.validateSolution(paths, sum_of_costs, 0);
                int delay = sum_of_costs - sum_of_distances;
                cout << "[LNS] Initial solution cost = " << initial_sum_of_costs << ", "
                     << "runtime = " << initial_solution_runtime
                     << ", delay = " << delay
                     << ", valid = " << (valid ? "yes" : "no") << endl;
            }
            if (allow_conflict_seed)
            {
                if (screen > 1)
                    cout << "[LNS] Initial repair completed; skip further replanning." << endl;
                return true;
            }
        }
        else
        {
            cout << "[LNS] Failed to find an initial solution in "
                 << runtime << " seconds after  " << restart_times << " restarts" << endl;
            return false; // terminate because no initial solution is found
        }
    }
    else
    {
        if (initial_sum_of_costs < 0)
            initial_sum_of_costs = sum_of_costs;
        iteration_stats.emplace_back(neighbor.agents.size(),
                                     initial_sum_of_costs, runtime, initial_iteration_label);
        if (screen >= 2)
        {
            cout << "[LNS] Replan-only mode: starting cost = "
                 << initial_sum_of_costs << endl;
        }
    }

    if (screen > 1)
        cout << "[LNS] Start replanning iterations..." << endl;

    while (runtime < time_limit &&
           (num_of_iterations < 0 || iteration_stats.size() <= num_of_iterations))
    {
        if (frozen_initial_only && !frozen_agents.empty())
        {
            // Frozen agents only apply to seeding; clear before first neighborhood step.
            frozen_agents.assign(frozen_agents.size(), false);
            frozen_initial_only = false;
        }
        if (uniform_neighbor == 1)
            neighbor_size = sampleNeighborSizeExp();
        else if (uniform_neighbor == 2)
            neighbor_size = sampleNeighborSizeRange();
        else
            neighbor_size = base_neighbor_size;
        runtime =((fsec)(Time::now() - start_time)).count();
        if (screen >= 1 && !allow_conflict_seed)
            validateSolution();
        if (ALNS)
            chooseDestroyHeuristicbyALNS();

        switch (destroy_strategy)
        {
            case RANDOMWALK:
                succ = generateNeighborByRandomWalk();
                break;
            case INTERSECTION:
                succ = generateNeighborByIntersection();
                break;
            case RANDOMWALKPROB:
                succ = generateNeighborByRandomWalkProb();
                break;
            case RANDOMAGENTS:
                neighbor.agents.resize(agents.size());
                for (int i = 0; i < (int)agents.size(); i++)
                    neighbor.agents[i] = i;
                if (neighbor.agents.size() > neighbor_size)
                {
                    std::random_shuffle(neighbor.agents.begin(), neighbor.agents.end());
                    neighbor.agents.resize(neighbor_size);
                }
                succ = true;
                break;
            default:
                cerr << "Wrong neighbor generation strategy" << endl;
                exit(-1);
        }
        if(!succ)
            continue;

        // store the neighbor information
        neighbor.old_paths.resize(neighbor.agents.size());
        neighbor.old_sum_of_costs = 0;
        for (int i = 0; i < (int)neighbor.agents.size(); i++)
        {
            if (replan_algo_name == "PP")
                neighbor.old_paths[i] = agents[neighbor.agents[i]].path;
            path_table.deletePath(neighbor.agents[i], agents[neighbor.agents[i]].path);
            neighbor.old_sum_of_costs += agents[neighbor.agents[i]].path.size() - 1;
        }

        if (replan_algo_name == "EECBS")
            succ = runEECBS();
        else if (replan_algo_name == "CBS")
            succ = runCBS();
        else if (replan_algo_name == "PP")
            succ = runPP();
        else if (replan_algo_name == "PBS")
            succ = runPBS();
        else
        {
            cerr << "Wrong replanning strategy" << endl;
            exit(-1);
        }

        if (ALNS) // update destroy heuristics
        {
            if (neighbor.old_sum_of_costs > neighbor.sum_of_costs )
                destroy_weights[selected_neighbor] =
                        reaction_factor * (neighbor.old_sum_of_costs - neighbor.sum_of_costs) / neighbor.agents.size()
                        + (1 - reaction_factor) * destroy_weights[selected_neighbor];
            else
                destroy_weights[selected_neighbor] =
                        (1 - decay_factor) * destroy_weights[selected_neighbor];
        }
        runtime = ((fsec)(Time::now() - start_time)).count();
        sum_of_costs += neighbor.sum_of_costs - neighbor.old_sum_of_costs;
        if (screen >= 1 && (screen > 2 || iteration_stats.size() % 100 == 0))
            cout << "[LNS] Iteration " << iteration_stats.size()
                 << ", solution cost = " << sum_of_costs << endl;
        iteration_stats.emplace_back(neighbor.agents.size(), sum_of_costs, runtime, replan_algo_name);
    }


    average_group_size = - iteration_stats.front().num_of_agents;
    for (const auto& data : iteration_stats)
        average_group_size += data.num_of_agents;
    if (average_group_size > 0)
        average_group_size /= (double)(iteration_stats.size() - 1);

    cout << "[LNS][RESULT] " << getSolverName() << ": "
         << "runtime = " << runtime << ", "
         << "iterations = " << iteration_stats.size() << ", "
         << "solution cost = " << sum_of_costs << ", "
         << "initial solution cost = " << initial_sum_of_costs << ", "
         << "final delay = " << sum_of_costs - sum_of_distances << ", "
         << "failed iterations = " << num_of_failures << endl;
    return true;
}


bool LNS::getInitialSolution()
{
    // determine replanned agents; keep frozen agents fixed
    neighbor.agents.clear();
    neighbor.old_paths.clear();
    int frozen_cost = 0;
    int replanned_old_cost = 0;
    for (int i = 0; i < (int)agents.size(); i++)
    {
        if ((int)frozen_agents.size() > i && frozen_agents[i])
        {
            frozen_cost += (int)agents[i].path.size() - 1;
            continue;
        }
        neighbor.agents.push_back(i);
        neighbor.old_paths.push_back(agents[i].path);
        replanned_old_cost += (int)agents[i].path.size() - 1;
    }
    neighbor.old_sum_of_costs = replanned_old_cost;
    neighbor.sum_of_costs = 0;
    for (int id : neighbor.agents)
        path_table.deletePath(id, agents[id].path);
    if (neighbor.agents.empty())
    {
        neighbor.sum_of_costs = frozen_cost;
        initial_sum_of_costs = neighbor.sum_of_costs;
        sum_of_costs = neighbor.sum_of_costs;
        return true;
    }

    bool succ = false;
    if (init_algo_name == "EECBS")
        succ = runEECBS();
    else if (init_algo_name == "PP")
        succ = runPP();
    else if (init_algo_name == "PIBT")
        succ = runPIBT();
    else if (init_algo_name == "PPS")
        succ = runPPS();
    else if (init_algo_name == "winPIBT")
        succ = runWinPIBT();
    else if (init_algo_name == "CBS")
        succ = runCBS();
    else
    {
        cerr <<  "Initial MAPF solver " << init_algo_name << " does not exist!" << endl;
        exit(-1);
    }
    if (succ)
    {
        neighbor.sum_of_costs += frozen_cost;
        initial_sum_of_costs = neighbor.sum_of_costs;
        sum_of_costs = neighbor.sum_of_costs;
        if (screen > 1)
        {
            cout << "[LNS] Initial solution (with frozen agents) total cost = "
                 << sum_of_costs << " (frozen = " << frozen_cost << ")" << endl;
        }
        if (screen >= 1)
            validateSolution();
        return true;
    }
    else
    {
        if (screen > 1)
        {
            cout << "[LNS] Initial solver (" << init_algo_name << ") failed; "
                 << "frozen cost = " << frozen_cost << endl;
        }
        // restore deleted paths
        for (size_t idx = 0; idx < neighbor.agents.size(); ++idx)
        {
            int id = neighbor.agents[idx];
            agents[id].path = neighbor.old_paths[idx];
            path_table.insertPath(id, agents[id].path);
        }
        return false;
    }

}

bool LNS::runEECBS()
{
    vector<SingleAgentSolver*> search_engines;
    search_engines.reserve(neighbor.agents.size());
    for (int i : neighbor.agents)
    {
        search_engines.push_back(agents[i].path_planner);
    }

    ECBS ecbs(search_engines, screen - 1, &path_table);
    ecbs.setPrioritizeConflicts(true);
    ecbs.setDisjointSplitting(false);
    ecbs.setBypass(true);
    ecbs.setRectangleReasoning(true);
    ecbs.setCorridorReasoning(true);
    ecbs.setHeuristicType(heuristics_type::WDG, heuristics_type::GLOBAL);
    ecbs.setTargetReasoning(true);
    ecbs.setMutexReasoning(false);
    ecbs.setConflictSelectionRule(conflict_selection::EARLIEST);
    ecbs.setNodeSelectionRule(node_selection::NODE_CONFLICTPAIRS);
    ecbs.setSavingStats(false);
    double w;
    if (iteration_stats.empty())
        w = 5; // initial run
    else
        w = 1.1; // replan
    ecbs.setHighLevelSolver(high_level_solver_type::EES, w);
    runtime = ((fsec)(Time::now() - start_time)).count();
    double T = time_limit - runtime;
    if (!iteration_stats.empty()) // replan
        T = min(T, replan_time_limit);
    bool succ = ecbs.solve(T, 0);
    if (succ && ecbs.solution_cost < neighbor.old_sum_of_costs) // accept new paths
    {
        auto id = neighbor.agents.begin();
        for (size_t i = 0; i < neighbor.agents.size(); i++)
        {
            agents[*id].path = *ecbs.paths[i];
            path_table.insertPath(agents[*id].id, agents[*id].path);
            ++id;
        }
        neighbor.sum_of_costs = ecbs.solution_cost;
        if (sum_of_costs_lowerbound < 0)
            sum_of_costs_lowerbound = ecbs.getLowerBound();
    }
    else // stick to old paths
    {
        if (!neighbor.old_paths.empty())
        {
            for (int id : neighbor.agents)
            {
                path_table.insertPath(agents[id].id, agents[id].path);
            }
            neighbor.sum_of_costs = neighbor.old_sum_of_costs;
        }
        if (!succ)
            num_of_failures++;
    }
    return succ;
}
bool LNS::runPBS()
{
    // collect search engines for neighbor agents
    vector<SingleAgentSolver*> search_engines;
    search_engines.reserve(neighbor.agents.size());
    vector<const Path*> initial_paths;
    initial_paths.reserve(neighbor.agents.size());
    for (int i : neighbor.agents)
    {
        search_engines.push_back(agents[i].path_planner);
        initial_paths.push_back(&agents[i].path);
    }

    // build a PathTableWC mirror with non-neighbor agents fixed
    PathTableWC wc(instance.map_size, instance.getDefaultNumberOfAgents());
    for (int j = 0; j < (int)agents.size(); j++)
        wc.insertPath(agents[j].id, agents[j].path);
    for (int i : neighbor.agents)
        wc.deletePath(agents[i].id);

    PBS pbs(search_engines, wc, screen - 1, &path_table);
    runtime = ((fsec)(Time::now() - start_time)).count();
    double T = time_limit - runtime; // time limit
    if (!iteration_stats.empty()) // replan
        T = min(T, replan_time_limit);
    bool succ = pbs.solve(T, (int)neighbor.agents.size(), /*collision_threshold*/ 1);
    bool collision_free = pbs.best_node != nullptr && pbs.best_node->getCollidingPairs() == 0;

    if (succ && collision_free)
    {
        int new_cost = pbs.best_node ? pbs.best_node->sum_of_costs : neighbor.old_sum_of_costs;
        if (new_cost <= neighbor.old_sum_of_costs)
        {
            auto id = neighbor.agents.begin();
            for (size_t i = 0; i < neighbor.agents.size(); i++)
            {
                agents[*id].path = *pbs.paths[i];
                path_table.insertPath(agents[*id].id, agents[*id].path);
                ++id;
            }
            neighbor.sum_of_costs = new_cost;
            if (screen >= 2)
                cout << "[LNS][PBS] Replan succeeded, new cost = " << neighbor.sum_of_costs << endl;
            return true;
        }
    }
    else if (succ && !collision_free && screen >= 2)
    {
        cout << "[LNS][PBS] Replan aborted due to residual collisions (" << pbs.best_node->getCollidingPairs() << ")" << endl;
    }

    // stick to old paths
    if (!neighbor.old_paths.empty())
    {
        for (int id : neighbor.agents)
        {
            path_table.insertPath(agents[id].id, agents[id].path);
        }
        neighbor.sum_of_costs = neighbor.old_sum_of_costs;
    }
    if (screen >= 2)
        cout << "[LNS][PBS] Replan failed" << endl;
    num_of_failures++;
    return false;
}
bool LNS::runCBS()
{
    if (screen >= 2)
        cout << "old sum of costs = " << neighbor.old_sum_of_costs << endl;
    vector<SingleAgentSolver*> search_engines;
    search_engines.reserve(neighbor.agents.size());
    for (int i : neighbor.agents)
    {
        search_engines.push_back(agents[i].path_planner);
    }

    CBS cbs(search_engines, screen - 1, &path_table);
    cbs.setPrioritizeConflicts(true);
    cbs.setDisjointSplitting(false);
    cbs.setBypass(true);
    cbs.setRectangleReasoning(true);
    cbs.setCorridorReasoning(true);
    cbs.setHeuristicType(heuristics_type::WDG, heuristics_type::ZERO);
    cbs.setTargetReasoning(true);
    cbs.setMutexReasoning(false);
    cbs.setConflictSelectionRule(conflict_selection::EARLIEST);
    cbs.setNodeSelectionRule(node_selection::NODE_CONFLICTPAIRS);
    cbs.setSavingStats(false);
    cbs.setHighLevelSolver(high_level_solver_type::ASTAR, 1);
    runtime = ((fsec)(Time::now() - start_time)).count();
    double T = time_limit - runtime; // time limit
    if (!iteration_stats.empty()) // replan
        T = min(T, replan_time_limit);
    auto cbs_start = Time::now();
    bool succ = cbs.solve(T, 0);
    double cbs_runtime = ((fsec)(Time::now() - cbs_start)).count();
    if (screen >= 0)
    {
        cout << "[LNS][CBS] agents = " << neighbor.agents.size()
             << ", runtime = " << cbs_runtime
             << ", cost = " << (succ ? cbs.solution_cost : neighbor.old_sum_of_costs)
             << (succ ? "" : " (failed)") << endl;
    }
    if (succ && cbs.solution_cost <= neighbor.old_sum_of_costs) // accept new paths
    {
        auto id = neighbor.agents.begin();
        for (size_t i = 0; i < neighbor.agents.size(); i++)
        {
            agents[*id].path = *cbs.paths[i];
            path_table.insertPath(agents[*id].id, agents[*id].path);
            ++id;
        }
        neighbor.sum_of_costs = cbs.solution_cost;
        if (sum_of_costs_lowerbound < 0)
            sum_of_costs_lowerbound = cbs.getLowerBound();
    }
    else // stick to old paths
    {
        if (!neighbor.old_paths.empty())
        {
            for (int id : neighbor.agents)
            {
                path_table.insertPath(agents[id].id, agents[id].path);
            }
            neighbor.sum_of_costs = neighbor.old_sum_of_costs;

        }
        if (!succ)
            num_of_failures++;
    }
    return succ;
}
bool LNS::runPP()
{
    auto shuffled_agents = neighbor.agents;
    std::random_shuffle(shuffled_agents.begin(), shuffled_agents.end());
    if (screen >= 2) {
        for (auto id : shuffled_agents)
            cout << id << "(" << agents[id].path_planner->my_heuristic[agents[id].path_planner->start_location] <<
                "->" << agents[id].path.size() - 1 << "), ";
        cout << endl;
    }
    int remaining_agents = (int)shuffled_agents.size();
    auto p = shuffled_agents.begin();
    neighbor.sum_of_costs = 0;
    runtime = ((fsec)(Time::now() - start_time)).count();
    double T = time_limit - runtime; // time limit
    if (!iteration_stats.empty()) // replan
        T = min(T, replan_time_limit);
    auto time = Time::now();
    // build constraint table that already contains frozen agents
    ConstraintTable constraint_table(instance.num_of_cols, instance.map_size, &path_table);
    // ensure constraint table has all frozen agents inserted
    for (int i = 0; i < (int)agents.size(); i++)
    {
        if ((int)frozen_agents.size() > i && frozen_agents[i])
            constraint_table.insert2CT(agents[i].path);
    }
    while (p != shuffled_agents.end() && ((fsec)(Time::now() - time)).count() < T)
    {
        int id = *p;
        if (screen >= 3)
            cout << "Remaining agents = " << remaining_agents <<
                 ", remaining time = " << T - ((fsec)(Time::now() - time)).count() << " seconds. " << endl
                 << "Agent " << agents[id].id << endl;
        agents[id].path = agents[id].path_planner->findPath(constraint_table);
        if (agents[id].path.empty()) break;
        neighbor.sum_of_costs += (int)agents[id].path.size() - 1;
        if (neighbor.sum_of_costs >= neighbor.old_sum_of_costs)
            break;
        remaining_agents--;
        path_table.insertPath(agents[id].id, agents[id].path);
        ++p;
    }
    if (remaining_agents == 0 && neighbor.sum_of_costs <= neighbor.old_sum_of_costs) // accept new paths
    {
        return true;
    }
    else // stick to old paths
    {
        if (p != shuffled_agents.end())
            num_of_failures++;
        auto p2 = shuffled_agents.begin();
        while (p2 != p)
        {
            int a = *p2;
            path_table.deletePath(agents[a].id, agents[a].path);
            ++p2;
        }
        if (!neighbor.old_paths.empty())
        {
            p2 = neighbor.agents.begin();
            for (int i = 0; i < (int)neighbor.agents.size(); i++)
            {
                int a = *p2;
                agents[a].path = neighbor.old_paths[i];
                path_table.insertPath(agents[a].id, agents[a].path);
                ++p2;
            }
            neighbor.sum_of_costs = neighbor.old_sum_of_costs;
        }
        return false;
    }
}
bool LNS::runPPS(){
    auto shuffled_agents = neighbor.agents;
    std::random_shuffle(shuffled_agents.begin(), shuffled_agents.end());

    MAPF P = preparePIBTProblem(shuffled_agents);
    P.setTimestepLimit(pipp_option.timestepLimit);

    // seed for solver
    auto* MT_S = new std::mt19937(0);
    PPS solver(&P,MT_S);
    solver.setTimeLimit(time_limit);
//    solver.WarshallFloyd();
    bool result = solver.solve();
    if (result)
        updatePIBTResult(P.getA(),shuffled_agents);
    return result;
}
bool LNS::runPIBT(){
    auto shuffled_agents = neighbor.agents;
     std::random_shuffle(shuffled_agents.begin(), shuffled_agents.end());

    MAPF P = preparePIBTProblem(shuffled_agents);

    // seed for solver
    auto MT_S = new std::mt19937(0);
    PIBT solver(&P,MT_S);
    solver.setTimeLimit(time_limit);
    bool result = solver.solve();
    if (result)
        updatePIBTResult(P.getA(),shuffled_agents);
    return result;
}
bool LNS::runWinPIBT(){
    auto shuffled_agents = neighbor.agents;
    std::random_shuffle(shuffled_agents.begin(), shuffled_agents.end());

    MAPF P = preparePIBTProblem(shuffled_agents);
    P.setTimestepLimit(pipp_option.timestepLimit);

    // seed for solver
    auto MT_S = new std::mt19937(0);
    winPIBT solver(&P,pipp_option.windowSize,pipp_option.winPIBTSoft,MT_S);
    solver.setTimeLimit(time_limit);
    bool result = solver.solve();
    if (result)
        updatePIBTResult(P.getA(),shuffled_agents);
    return result;
}

MAPF LNS::preparePIBTProblem(vector<int>& shuffled_agents){

    // seed for problem and graph
    auto MT_PG = new std::mt19937(0);

//    Graph* G = new SimpleGrid(instance);
    Graph* G = new SimpleGrid(instance.getMapFile());

    std::vector<Task*> T;
    PIBT_Agents A;

    for (int i : shuffled_agents){
        assert(G->existNode(agents[i].path_planner->start_location));
        assert(G->existNode(agents[i].path_planner->goal_location));
        auto a = new PIBT_Agent(G->getNode( agents[i].path_planner->start_location));

//        PIBT_Agent* a = new PIBT_Agent(G->getNode( agents[i].path_planner.start_location));
        A.push_back(a);
        Task* tau = new Task(G->getNode( agents[i].path_planner->goal_location));


        T.push_back(tau);
        if(screen>=5){
            cout<<"Agent "<<i<<" start: " <<a->getNode()->getPos()<<" goal: "<<tau->getG().front()->getPos()<<endl;
        }
    }

    return MAPF(G, A, T, MT_PG);

}

void LNS::updatePIBTResult(const PIBT_Agents& A, vector<int>& shuffled_agents){
    int soc = 0;
    for (int i=0; i<A.size();i++){
        int a_id = shuffled_agents[i];

        agents[a_id].path.resize(A[i]->getHist().size());
        int last_goal_visit = 0;
        if(screen>=2)
            std::cout<<A[i]->logStr()<<std::endl;
        for (int n_index = 0; n_index < A[i]->getHist().size(); n_index++){
            auto n = A[i]->getHist()[n_index];
            agents[a_id].path[n_index] = PathEntry(n->v->getId());

            //record the last time agent reach the goal from a non-goal vertex.
            if(agents[a_id].path_planner->goal_location == n->v->getId()
                && n_index - 1>=0
                && agents[a_id].path_planner->goal_location !=  agents[a_id].path[n_index - 1].location)
                last_goal_visit = n_index;

        }
        //resize to last goal visit time
        agents[a_id].path.resize(last_goal_visit + 1);
        if(screen>=2)
            std::cout<<" Length: "<< agents[a_id].path.size() <<std::endl;
        if(screen>=5){
            cout <<"Agent "<<a_id<<":";
            for (auto loc : agents[a_id].path){
                cout <<loc.location<<",";
            }
            cout<<endl;
        }
        path_table.insertPath(agents[a_id].id, agents[a_id].path);
        soc += (int)agents[a_id].path.size()-1;
    }

    neighbor.sum_of_costs =soc;
}

void LNS::chooseDestroyHeuristicbyALNS()
{
    rouletteWheel();
    switch (selected_neighbor)
    {
        case 0 : destroy_strategy = RANDOMWALK; break;
        case 1 : destroy_strategy = INTERSECTION; break;
        case 2 : destroy_strategy = RANDOMAGENTS; break;
        case 3 : destroy_strategy = RANDOMWALKPROB; break;
        default : cerr << "ERROR" << endl; exit(-1);
    }
}

bool LNS::generateNeighborByIntersection()
{
    if (intersections.empty())
    {
        for (int i = 0; i < instance.map_size; i++)
        {
            if (!instance.isObstacle(i) && instance.getDegree(i) > 2)
                intersections.push_back(i);
        }
    }

    set<int> neighbors_set;
    auto pt = intersections.begin();
    std::advance(pt, rand() % intersections.size());
    int location = *pt;
    path_table.get_agents(neighbors_set, neighbor_size, location);
    if (neighbors_set.size() < neighbor_size)
    {
        set<int> closed;
        closed.insert(location);
        std::queue<int> open;
        open.push(location);
        while (!open.empty() && (int) neighbors_set.size() < neighbor_size)
        {
            int curr = open.front();
            open.pop();
            for (auto next : instance.getNeighbors(curr))
            {
                if (closed.count(next) > 0)
                    continue;
                open.push(next);
                closed.insert(next);
                if (instance.getDegree(next) >= 3)
                {
                    path_table.get_agents(neighbors_set, neighbor_size, next);
                    if ((int) neighbors_set.size() == neighbor_size)
                        break;
                }
            }
        }
    }
    neighbor.agents.assign(neighbors_set.begin(), neighbors_set.end());
    neighbor.agents.erase(std::remove_if(neighbor.agents.begin(), neighbor.agents.end(),
        [&](int id){ return (int)frozen_agents.size() > id && frozen_agents[id]; }),
        neighbor.agents.end());
    if (neighbor.agents.size() > neighbor_size)
    {
        std::random_shuffle(neighbor.agents.begin(), neighbor.agents.end());
        neighbor.agents.resize(neighbor_size);
    }
    if (screen >= 2)
        cout << "Generate " << neighbor.agents.size() << " neighbors by intersection " << location << endl;
    return true;
}
bool LNS::generateNeighborByRandomWalk()
{
    if (neighbor_size >= (int)agents.size())
    {
        neighbor.agents.resize(agents.size());
        for (int i = 0; i < (int)agents.size(); i++)
            neighbor.agents[i] = i;
        neighbor.agents.erase(std::remove_if(neighbor.agents.begin(), neighbor.agents.end(),
            [&](int id){ return (int)frozen_agents.size() > id && frozen_agents[id]; }),
            neighbor.agents.end());
        return true;
    }

    int a = findMostDelayedAgent();
    if (a < 0)
        return false;
    
    set<int> neighbors_set;
    neighbors_set.insert(a);
    randomWalk(a, agents[a].path[0].location, 0, neighbors_set, neighbor_size, (int) agents[a].path.size() - 1);
    int count = 0;
    while (neighbors_set.size() < neighbor_size && count < 10)
    {
        int t = rand() % agents[a].path.size();
        randomWalk(a, agents[a].path[t].location, t, neighbors_set, neighbor_size, (int) agents[a].path.size() - 1);
        count++;
        // select the next agent randomly
        int idx = rand() % neighbors_set.size();
        int i = 0;
        for (auto n : neighbors_set)
        {
            if (i == idx)
            {
                a = n;
                break;
            }
            i++;
        }
    }
    if (neighbors_set.size() < 2)
        return false;
    neighbor.agents.assign(neighbors_set.begin(), neighbors_set.end());
    neighbor.agents.erase(std::remove_if(neighbor.agents.begin(), neighbor.agents.end(),
        [&](int id){ return (int)frozen_agents.size() > id && frozen_agents[id]; }),
        neighbor.agents.end());
    if (screen >= 2)
        cout << "Generate " << neighbor.agents.size() << " neighbors by random walks of agent " << a
             << "(" << agents[a].path_planner->my_heuristic[agents[a].path_planner->start_location]
             << "->" << agents[a].path.size() - 1 << ")" << endl;

    return true;
}

bool LNS::generateNeighborByRandomWalkProb()
{
    if (neighbor_size >= (int)agents.size())
    {
        neighbor.agents.resize(agents.size());
        for (int i = 0; i < (int)agents.size(); i++)
            neighbor.agents[i] = i;
        neighbor.agents.erase(std::remove_if(neighbor.agents.begin(), neighbor.agents.end(),
            [&](int id){ return (int)frozen_agents.size() > id && frozen_agents[id]; }),
            neighbor.agents.end());
        return true;
    }

    delayed_agents.clear();
    delay_list.clear();
    for (int i = 0; i < (int)agents.size(); i++)
    {
        if ((int)frozen_agents.size() > i && frozen_agents[i])
            continue;
        int agent_delay = agents[i].getNumOfDelays();
        if (agent_delay > 0)
        {
            delayed_agents.push_back(i);
            double weight = static_cast<double>(agent_delay);
            if (tabu_list.find(i) != tabu_list.end())
                weight *= tabu_discount;
            delay_list.push_back(max(0.0, weight));
        }
    }

    if (delayed_agents.empty())
    {
        tabu_list.clear();
        return generateNeighborByRandomWalk();
    }

    set<int> neighbors_set;
    int count = 0;
    while ((int) neighbors_set.size() < neighbor_size && count < 10)
    {
        int a = findAgentBasedOnDelay();
        if (a < 0)
            break;
        int t = rand() % agents[a].path.size();
        randomWalk(a, agents[a].path[t].location, t, neighbors_set, neighbor_size,
                   (int) agents[a].path.size() - 1);
        count++;
    }
    if (neighbors_set.size() < 2)
        return false;
    neighbor.agents.assign(neighbors_set.begin(), neighbors_set.end());
    neighbor.agents.erase(std::remove_if(neighbor.agents.begin(), neighbor.agents.end(),
        [&](int id){ return (int)frozen_agents.size() > id && frozen_agents[id]; }),
        neighbor.agents.end());
    if (screen >= 2)
        cout << "Generate " << neighbor.agents.size() << " neighbors by RandomWalkProb" << endl;
    return true;
}

int LNS::findMostDelayedAgent()
{
    int a = -1;
    int max_delays = -1;
    for (int i = 0; i < agents.size(); i++)
    {
        if ((int)frozen_agents.size() > i && frozen_agents[i])
            continue;
        if (tabu_list.find(i) != tabu_list.end())
            continue;
        int delays = agents[i].getNumOfDelays();
        if (max_delays < delays)
        {
            a = i;
            max_delays = delays;
        }
    }
    if (max_delays == 0)
    {
        tabu_list.clear();
        return -1;
    }
    tabu_list.insert(a);
    if (tabu_list.size() == agents.size())
        tabu_list.clear();
    return a;
}

int LNS::findAgentBasedOnDelay()
{
    if (delayed_agents.empty() || delay_list.empty())
    {
        tabu_list.clear();
        return -1;
    }
    double total_weight = 0;
    for (double weight : delay_list)
        total_weight += weight;
    if (total_weight <= 0)
    {
        tabu_list.clear();
        return -1;
    }
    double pick = ((double) rand() / RAND_MAX) * total_weight;
    double cumulative = 0;
    size_t index = 0;
    for (; index < delay_list.size(); index++)
    {
        cumulative += delay_list[index];
        if (pick <= cumulative)
            break;
    }
    if (index >= delayed_agents.size())
        index = delayed_agents.size() - 1;
    int agent = delayed_agents[index];
    if ((int)frozen_agents.size() > agent && frozen_agents[agent])
    {
        tabu_list.clear();
        return -1;
    }
    tabu_list.insert(agent);
    delay_list[index] = max(0.0, delay_list[index] * tabu_discount);
    if (tabu_list.size() == agents.size())
        tabu_list.clear();
    return agent;
}

int LNS::findRandomAgent() const
{
    vector<int> candidates;
    candidates.reserve(agents.size());
    for (int i = 0; i < (int)agents.size(); ++i)
    {
        if ((int)frozen_agents.size() > i && frozen_agents[i])
            continue;
        candidates.push_back(i);
    }
    if (candidates.empty())
        return -1;
    int idx = rand() % candidates.size();
    return candidates[idx];
}

// a random walk with path that is shorter than upperbound and has conflicting with neighbor_size agents
void LNS::randomWalk(int agent_id, int start_location, int start_timestep,
                     set<int>& conflicting_agents, int neighbor_size, int upperbound)
{
    int loc = start_location;
    for (int t = start_timestep; t < upperbound; t++)
    {
        auto next_locs = instance.getNeighbors(loc);
        next_locs.push_back(loc);
        while (!next_locs.empty())
            {
                int step = rand() % next_locs.size();
                auto it = next_locs.begin();
                advance(it, step);
                int next_h_val = agents[agent_id].path_planner->my_heuristic[*it];
                if (t + 1 + next_h_val < upperbound) // move to this location
                {
                    path_table.getConflictingAgents(agent_id, conflicting_agents, loc, *it, t + 1);
                    for (auto iter = conflicting_agents.begin(); iter != conflicting_agents.end(); )
                    {
                        int aid = *iter;
                        if ((int)frozen_agents.size() > aid && frozen_agents[aid])
                            iter = conflicting_agents.erase(iter);
                        else
                            ++iter;
                    }
                    loc = *it;
                    break;
                }
                next_locs.erase(it);
            }
        if (next_locs.empty() || conflicting_agents.size() >= neighbor_size)
            break;
    }
}

void LNS::validateSolution() const
{
    int sum = 0;
    for (const auto& a1_ : agents)
    {
        if (a1_.path.empty())
        {
            cerr << "No solution for agent " << a1_.id << endl;
            exit(-1);
        }
        else if (a1_.path_planner->start_location != a1_.path.front().location)
        {
            cerr << "The path of agent " << a1_.id << " starts from location " << a1_.path.front().location
                << ", which is different from its start location " << a1_.path_planner->start_location << endl;
            exit(-1);
        }
        else if (a1_.path_planner->goal_location != a1_.path.back().location)
        {
            cerr << "The path of agent " << a1_.id << " ends at location " << a1_.path.back().location
                 << ", which is different from its goal location " << a1_.path_planner->goal_location << endl;
            exit(-1);
        }
        for (int t = 1; t < (int) a1_.path.size(); t++ )
        {
            if (!instance.validMove(a1_.path[t - 1].location, a1_.path[t].location))
            {
                cerr << "The path of agent " << a1_.id << " jump from "
                     << a1_.path[t - 1].location << " to " << a1_.path[t].location
                     << " between timesteps " << t - 1 << " and " << t << endl;
                exit(-1);
            }
        }
        sum += (int) a1_.path.size() - 1;
        for (const auto  & a2_: agents)
        {
            if (a1_.id >= a2_.id || a2_.path.empty())
                continue;
            const auto & a1 = a1_.path.size() <= a2_.path.size()? a1_ : a2_;
            const auto & a2 = a1_.path.size() <= a2_.path.size()? a2_ : a1_;
            int t = 1;
            for (; t < (int) a1.path.size(); t++)
            {
                if (a1.path[t].location == a2.path[t].location) // vertex conflict
                {
                    cerr << "Find a vertex conflict between agents " << a1.id << " and " << a2.id <<
                            " at location " << a1.path[t].location << " at timestep " << t << endl;
                    exit(-1);
                }
                else if (a1.path[t].location == a2.path[t - 1].location &&
                        a1.path[t - 1].location == a2.path[t].location) // edge conflict
                {
                    cerr << "Find an edge conflict between agents " << a1.id << " and " << a2.id <<
                         " at edge (" << a1.path[t - 1].location << "," << a1.path[t].location <<
                         ") at timestep " << t << endl;
                    exit(-1);
                }
            }
            int target = a1.path.back().location;
            for (; t < (int) a2.path.size(); t++)
            {
                if (a2.path[t].location == target)  // target conflict
                {
                    cerr << "Find a target conflict where agent " << a2.id << " (of length " << a2.path.size() - 1<<
                         ") traverses agent " << a1.id << " (of length " << a1.path.size() - 1<<
                         ")'s target location " << target << " at timestep " << t << endl;
                    exit(-1);
                }
            }
        }
    }
    if (sum_of_costs != sum)
    {
        cerr << "The computed sum of costs " << sum_of_costs <<
             " is different from the sum of the paths in the solution " << sum << endl;
        exit(-1);
    }
}

void LNS::writeIterStatsToFile(const string & file_name) const
{
    if (init_lns != nullptr)
    {
        init_lns->writeIterStatsToFile(file_name + "-initLNS.csv");
    }
    if (iteration_stats.size() <= 1)
        return;
    string name = file_name;
    if (use_init_lns or num_of_iterations > 0)
        name += "-LNS.csv";
    else
        name += "-" + init_algo_name + ".csv";
    std::ofstream output;
    output.open(name);
    // header
    output << "num of agents," <<
           "sum of costs," <<
           "runtime," <<
           "cost lowerbound," <<
           "sum of distances," <<
           "MAPF algorithm" << endl;

    for (const auto &data : iteration_stats)
    {
        output << data.num_of_agents << "," <<
               data.sum_of_costs << "," <<
               data.runtime << "," <<
               max(sum_of_costs_lowerbound, sum_of_distances) << "," <<
               sum_of_distances << "," <<
               data.algorithm << endl;
    }
    output.close();
}

void LNS::writeResultToFile(const string & file_name) const
{
    if (init_lns != nullptr)
    {
        init_lns->writeResultToFile(file_name + "-initLNS.csv", sum_of_distances, preprocessing_time);
    }
    string name = file_name;
    if (use_init_lns or num_of_iterations > 0)
        name += "-LNS.csv";
    else
        name += "-" + init_algo_name + ".csv";
    std::ifstream infile(name);
    bool exist = infile.good();
    infile.close();
    if (!exist)
    {
        ofstream addHeads(name);
        addHeads << "runtime,solution cost,initial solution cost,lower bound,sum of distance,final delay," <<
                 "iterations," <<
                 "group size," <<
                 "runtime of initial solution,restart times,area under curve," <<
                 "LL expanded nodes,LL generated,LL reopened,LL runs," <<
                 "preprocessing runtime,solver name,instance name" << endl;
        addHeads.close();
    }
    uint64_t num_LL_expanded = 0, num_LL_generated = 0, num_LL_reopened = 0, num_LL_runs = 0;
    for (auto & agent : agents)
    {
        agent.path_planner->reset();
        num_LL_expanded += agent.path_planner->accumulated_num_expanded;
        num_LL_generated += agent.path_planner->accumulated_num_generated;
        num_LL_reopened += agent.path_planner->accumulated_num_reopened;
        num_LL_runs += agent.path_planner->num_runs;
    }
    double auc = 0;
    if (!iteration_stats.empty())
    {
        auto prev = iteration_stats.begin();
        auto curr = prev;
        ++curr;
        while (curr != iteration_stats.end() && curr->runtime < time_limit)
        {
            auc += (prev->sum_of_costs - sum_of_distances) * (curr->runtime - prev->runtime);
            prev = curr;
            ++curr;
        }
        auc += (prev->sum_of_costs - sum_of_distances) * (time_limit - prev->runtime);
    }
    ofstream stats(name, std::ios::app);
    stats << runtime << "," << sum_of_costs << "," << initial_sum_of_costs << "," <<
          max(sum_of_distances, sum_of_costs_lowerbound) << "," << sum_of_distances << "," <<
          (sum_of_costs - sum_of_distances) << "," <<
          iteration_stats.size() << "," << average_group_size << "," <<
          initial_solution_runtime << "," << restart_times << "," << auc << "," <<
          num_LL_expanded << "," << num_LL_generated << "," << num_LL_reopened << "," << num_LL_runs << "," <<
          preprocessing_time << "," << getSolverName() << "," << instance.getInstanceName() << endl;
    stats.close();
}

void LNS::writePathsToFile(const string & file_name) const
{
    std::ofstream output;
    output.open(file_name);
    // header
    // output << agents.size() << endl;

    for (const auto &agent : agents)
    {
        output << "Agent " << agent.id << ":";
        for (const auto &state : agent.path)
            output << "(" << instance.getRowCoordinate(state.location) << "," <<
                            instance.getColCoordinate(state.location) << ")->";
        output << endl;
    }
    output.close();
}

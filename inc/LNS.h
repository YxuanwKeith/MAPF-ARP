#pragma once
#include "BasicLNS.h"
#include "InitLNS.h"

//pibt related
#include "simplegrid.h"
#include "pibt_agent.h"
#include "problem.h"
#include "mapf.h"
#include "pibt.h"
#include "pps.h"
#include "winpibt.h"

enum destroy_heuristic { RANDOMAGENTS, RANDOMWALK, INTERSECTION, RANDOMWALKPROB, DESTORY_COUNT };

// TODO: adaptively change the neighbor size, that is,
// increase it if no progress is made for a while
// decrease it if replanning fails to find any solutions for several times

class LNS : public BasicLNS
{
public:
    vector<Agent> agents;
    double preprocessing_time = 0;
    double initial_solution_runtime = 0;
    int initial_sum_of_costs = -1;
    int sum_of_costs_lowerbound = -1;
    int sum_of_distances = -1;
    int restart_times = 0;

    LNS(const Instance& instance, double time_limit,
        const string & init_algo_name, const string & replan_algo_name, const string & destory_name,
        int neighbor_size, int num_of_iterations, bool init_lns, const string & init_destory_name, bool use_sipp,
        int screen, PIBTPPS_option pipp_option);
    ~LNS()
    {
        delete init_lns;
    }
    bool getInitialSolution();
    bool run();
    bool runReplanOnly();
    void validateSolution() const;
    void writeIterStatsToFile(const string & file_name) const;
    void writeResultToFile(const string & file_name) const;
    void writePathsToFile(const string & file_name) const;
    bool loadExternalSolution(const vector<Path>& initial_paths,
                              const string& label = "Imported",
                              bool skip_initial_phase = true,
                              bool allow_conflicts = false);
    void setFrozenAgents(const std::vector<char>& frozen, bool initial_only = false);
    string getSolverName() const override { return "LNS(" + init_algo_name + ";" + replan_algo_name + ")"; }
    int getInitialSumOfCosts() const { return initial_sum_of_costs; }
    double getInitialSolutionRuntime() const { return initial_solution_runtime; }
    int getFinalDelay() const { return sum_of_costs - sum_of_distances; }
    void setReplanTimeLimit(double limit);
    void setUniformNeighborMode(int mode);
    void setTabuDiscount(double discount);
private:
    InitLNS* init_lns = nullptr;
    string init_algo_name;
    string replan_algo_name;
    string initial_iteration_label;
    bool use_init_lns; // use LNS to find initial solutions
    destroy_heuristic destroy_strategy = RANDOMWALK;
    int num_of_iterations;
    string init_destory_name;
    PIBTPPS_option pipp_option;
    const int base_neighbor_size;
    bool imported_initial_solution = false;
    bool allow_conflict_seed = false;
    std::vector<char> frozen_agents;
    bool frozen_initial_only = false;

    vector<int> delayed_agents;
    vector<double> delay_list;
    double tabu_discount = 1.0;
    int uniform_neighbor = 0;

    PathTable path_table; // 1. stores the paths of all agents in a time-space table;
    // 2. avoid making copies of this variable as much as possible.
    unordered_set<int> tabu_list; // used by randomwalk strategy
    list<int> intersections;

    bool runEECBS();
    bool runCBS();
    bool runPP();
    bool runPIBT();
    bool runPPS();
    bool runWinPIBT();
    bool runPBS();
    bool runInternal(bool skip_initialization);


    MAPF preparePIBTProblem(vector<int>& shuffled_agents);
    void updatePIBTResult(const PIBT_Agents& A, vector<int>& shuffled_agents);

    void chooseDestroyHeuristicbyALNS();

    bool generateNeighborByRandomWalk();
    bool generateNeighborByRandomWalkProb();
    bool generateNeighborByIntersection();

    int findMostDelayedAgent();
    int findAgentBasedOnDelay();
    int findRandomAgent() const;
    void randomWalk(int agent_id, int start_location, int start_timestep,
                    set<int>& neighbor, int neighbor_size, int upperbound);
};
